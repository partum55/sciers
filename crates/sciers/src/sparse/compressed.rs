//! Compressed matrices: CSR, and with it CSC and BSR, on the kernels of SciPy's `sparsetools` (`csr.h`, `bsr.h`).

use numers::{Array, DType, Error, RawBool, Result};

use super::value::{
    Index, Value, array, elements, index_dtype, value_dtype, with_index, with_value,
};
use crate::par::{WORK, for_each, simd};

/// An element-wise operation on two sparse matrices, applied where either has an entry.
///
/// Division by zero gives zero for integers. The comparisons give a matrix of booleans; `Eq` is not among them
/// because it is true where neither matrix has an entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Max,
    Min,
    Ne,
    Lt,
    Gt,
    Le,
    Ge,
}

/// A matrix in compressed sparse rows: the columns and values of row `i` are `indices[indptr[i]..indptr[i + 1]]` and
/// the values there. Columns may come in any order, and more than once, in which case their values add up.
///
/// The same three arrays of a matrix in compressed sparse *columns* are those of its transpose, so CSC matrices are
/// handled as that. With blocks larger than 1 by 1 this is block sparse rows: indices count blocks, and `data` holds
/// the values of each block row by row.
#[derive(Clone, Debug)]
pub struct Compressed {
    rows: usize,
    cols: usize,
    block: (usize, usize),
    indptr: Array,
    indices: Array,
    data: Array,
}

fn invalid(what: &str) -> Error {
    Error::Value(what.into())
}

/// Checks `indptr` for `rows` rows and gives the number of stored entries.
fn check_pointers<I: Index>(p: &[I], rows: usize, len: usize) -> Result<usize> {
    if p.len() != rows + 1 {
        return Err(invalid(
            "index pointer size should be the number of rows plus one",
        ));
    }
    // Folds, unlike `any` and `all`, are vectorized: these checks run before every operation.
    if p[0] != I::NIL || simd(|| p.windows(2).fold(false, |bad, w| bad | (w[0] > w[1]))) {
        return Err(invalid(
            "index pointer should start with 0 and be non-decreasing",
        ));
    }
    let nnz = p[rows].at();
    if nnz > len {
        return Err(invalid(
            "Last value of index pointer should be less than the size of index and data arrays",
        ));
    }
    Ok(nnz)
}

/// Checks that all of `idx` are in `0..n`.
fn check_range<I: Index>(idx: &[I], n: usize) -> Result<()> {
    match simd(|| idx.iter().fold(true, |ok, &j| ok & j.below(n))) {
        true => Ok(()),
        false => Err(invalid("index out of bounds")),
    }
}

/// Indices in `-n..n` as positions, negative ones counted from the end.
fn wrapped<I: Index>(idx: &[I], n: usize) -> Result<Vec<usize>> {
    idx.iter()
        .map(|&j| {
            let j = j.wide();
            let k = if j < 0 { j + n as i64 } else { j };
            usize::try_from(k)
                .ok()
                .filter(|&k| k < n)
                .ok_or_else(|| invalid("index out of bounds"))
        })
        .collect()
}

#[inline]
fn row<I: Index>(p: &[I], i: usize) -> std::ops::Range<usize> {
    p[i].at()..p[i + 1].at()
}

/// Whether the columns of every row increase, strictly if `strict`.
fn ordered<I: Index>(p: &[I], j: &[I], strict: bool) -> bool {
    let (first, last) = (p[0].at(), p[p.len() - 1].at());
    if p.windows(2).any(|w| w[0] > w[1]) {
        return false;
    }
    if last - first < 2 {
        return true;
    }
    let falls = |a: I, b: I| usize::from(if strict { a >= b } else { a > b });
    // All the falls, less those from the last entry of a row to the first of the next one: rows are short as a rule, and
    // a loop over the entries of each would be mostly mispredicted branches.
    let j = &j[..last];
    let all = simd(|| {
        let next = j[first + 1..].iter();
        j[first..]
            .iter()
            .zip(next)
            .fold(0, |n, (&a, &b)| n + falls(a, b))
    });
    let between = p.windows(2).fold(0, |n, w| {
        let starts = usize::from(w[0] < w[1] && w[1].at() < last);
        let at = w[1].at().clamp(1, last - 1);
        n + starts * falls(j[at - 1], j[at])
    });
    all == between
}

/// `y += A x` for one row and the columns `c..c + W` of `x`, a matrix with as many as `y`.
#[inline(always)]
fn dot_columns<const W: usize, I: Index, T: Value>(
    j: &[I],
    a: &[T],
    x: &[T],
    y: &mut [T],
    c: usize,
) {
    let k = y.len();
    let mut sums: [T; W] = std::array::from_fn(|i| y[c + i]);
    for (j, &a) in j.iter().zip(a) {
        let x = &x[j.at() * k + c..][..W];
        for (s, &x) in sums.iter_mut().zip(x) {
            *s = s.add(a.mul(x));
        }
    }
    y[c..][..W].copy_from_slice(&sums);
}

/// `y += A x` for `k` vectors in the columns of `x`, or `A^T x` if `transpose`.
#[allow(clippy::too_many_arguments)]
fn dot<I: Index, T: Value>(
    block: (usize, usize),
    p: &[I],
    j: &[I],
    a: &[T],
    x: &[T],
    y: &mut [T],
    k: usize,
    transpose: bool,
) {
    let (r, c) = block;
    if (r, c) == (1, 1) {
        match (transpose, k) {
            (_, 0) => {}
            (false, _) => {
                // The rows are shared out in parts with as many entries.
                let nnz = p[p.len() - 1].at();
                let parts = if nnz * k < WORK { 1 } else { 16 };
                let mut items = Vec::with_capacity(parts);
                let (mut left, mut start) = (y, 0);
                for n in 1..=parts {
                    let to = match n == parts {
                        true => p.len() - 1,
                        false => p.partition_point(|p| p.at() < nnz * n / parts).max(start),
                    };
                    let (these, rest) = left.split_at_mut((to - start) * k);
                    items.push((start, these));
                    (left, start) = (rest, to);
                }
                for_each(items, nnz * k, |_, (start, y)| {
                    let p = &p[start..];
                    if k > 1 {
                        for (y, w) in y.chunks_exact_mut(k).zip(p.windows(2)) {
                            let row = w[0].at()..w[1].at();
                            let (j, a) = (&j[row.clone()], &a[row]);
                            let mut c = 0;
                            while c + 8 <= k {
                                dot_columns::<8, _, _>(j, a, x, y, c);
                                c += 8;
                            }
                            if c + 4 <= k {
                                dot_columns::<4, _, _>(j, a, x, y, c);
                                c += 4;
                            }
                            if c + 2 <= k {
                                dot_columns::<2, _, _>(j, a, x, y, c);
                                c += 2;
                            }
                            if c < k {
                                dot_columns::<1, _, _>(j, a, x, y, c);
                            }
                        }
                        return;
                    }
                    // One walk over the entries of all rows, which are short as a rule.
                    let first = p[0].at();
                    let mut entries = j[first..].iter().zip(&a[first..]);
                    for (y, w) in y.iter_mut().zip(p.windows(2)) {
                        for _ in w[0].at()..w[1].at() {
                            let Some((j, &a)) = entries.next() else {
                                break;
                            };
                            *y = y.add(a.mul(x[j.at()]));
                        }
                    }
                });
            }
            (true, 1) => {
                for (&x, w) in x.iter().zip(p.windows(2)) {
                    let row = w[0].at()..w[1].at();
                    for (j, &a) in j[row.clone()].iter().zip(&a[row]) {
                        let y = &mut y[j.at()];
                        *y = y.add(a.mul(x));
                    }
                }
            }
            (true, _) => {
                for i in 0..p.len() - 1 {
                    for n in row(p, i) {
                        let to = j[n].at();
                        for (y, &x) in y[to * k..][..k].iter_mut().zip(&x[i * k..][..k]) {
                            *y = y.add(a[n].mul(x));
                        }
                    }
                }
            }
        }
        return;
    }
    for i in 0..p.len() - 1 {
        for n in row(p, i) {
            let col = j[n].at();
            for bi in 0..r {
                for bj in 0..c {
                    let v = a[n * r * c + bi * c + bj];
                    let (mut to, mut from) = (i * r + bi, col * c + bj);
                    if transpose {
                        std::mem::swap(&mut to, &mut from);
                    }
                    for (y, &x) in y[to * k..(to + 1) * k]
                        .iter_mut()
                        .zip(&x[from * k..(from + 1) * k])
                    {
                        *y = y.add(v.mul(x));
                    }
                }
            }
        }
    }
}

type Parts<I, T> = (Vec<I>, Vec<I>, Vec<T>);

/// The number of entries of `A B`.
fn product_size<I: Index>(ap: &[I], aj: &[I], bp: &[I], bj: &[I], cols: usize) -> Result<usize> {
    let mut mask = vec![usize::MAX; cols];
    let mut nnz = 0usize;
    for i in 0..ap.len() - 1 {
        let mut in_row = 0usize;
        for n in row(ap, i) {
            for m in row(bp, aj[n].at()) {
                let k = bj[m].at();
                if mask[k] != i {
                    mask[k] = i;
                    in_row += 1;
                }
            }
        }
        nnz = nnz.checked_add(in_row).ok_or(Error::Overflow)?;
    }
    Ok(nnz)
}

const UNSEEN: usize = usize::MAX;
const END: usize = usize::MAX - 1;

/// The SMMP algorithm: the sums of each row are gathered in a dense row, whose touched columns form a linked list.
#[allow(clippy::too_many_arguments)]
fn product<I: Index, T: Value>(
    ap: &[I],
    aj: &[I],
    a: &[T],
    bp: &[I],
    bj: &[I],
    b: &[T],
    cols: usize,
    size: usize,
) -> Parts<I, T> {
    let rows = ap.len() - 1;
    let (mut p, mut j, mut x) = (
        Vec::with_capacity(rows + 1),
        Vec::with_capacity(size),
        Vec::with_capacity(size),
    );
    let mut next = vec![UNSEEN; cols];
    let mut sums = vec![T::ZERO; cols];
    p.push(I::NIL);
    for i in 0..rows {
        let mut head = END;
        for n in row(ap, i) {
            let v = a[n];
            for m in row(bp, aj[n].at()) {
                let k = bj[m].at();
                sums[k] = sums[k].add(v.mul(b[m]));
                if next[k] == UNSEEN {
                    next[k] = head;
                    head = k;
                }
            }
        }
        while head != END {
            if sums[head].nonzero() {
                j.push(I::of(head));
                x.push(sums[head]);
            }
            let k = head;
            head = next[k];
            next[k] = UNSEEN;
            sums[k] = T::ZERO;
        }
        p.push(I::of(j.len()));
    }
    (p, j, x)
}

/// `A B` for blocks: `R` by `N` times `N` by `C`. Blocks of zeros are kept.
#[allow(clippy::too_many_arguments)]
fn block_product<I: Index, T: Value>(
    (r, n, c): (usize, usize, usize),
    ap: &[I],
    aj: &[I],
    a: &[T],
    bp: &[I],
    bj: &[I],
    b: &[T],
    cols: usize,
    size: usize,
) -> Parts<I, T> {
    let rows = ap.len() - 1;
    let (mut p, mut j) = (Vec::with_capacity(rows + 1), Vec::with_capacity(size));
    let mut x = vec![T::ZERO; size * r * c];
    let mut at = vec![UNSEEN; cols];
    p.push(I::NIL);
    for i in 0..rows {
        let start = j.len();
        for s in row(ap, i) {
            for t in row(bp, aj[s].at()) {
                let k = bj[t].at();
                if at[k] == UNSEEN {
                    at[k] = j.len();
                    j.push(I::of(k));
                }
                let out = &mut x[at[k] * r * c..][..r * c];
                for u in 0..r {
                    for v in 0..n {
                        let left = a[s * r * n + u * n + v];
                        for (o, &right) in out[u * c..][..c]
                            .iter_mut()
                            .zip(&b[t * n * c + v * c..][..c])
                        {
                            *o = o.add(left.mul(right));
                        }
                    }
                }
            }
        }
        for &k in &j[start..] {
            at[k.at()] = UNSEEN;
        }
        p.push(I::of(j.len()));
    }
    (p, j, x)
}

/// `op` of two matrices of the same shape, entry by entry, without the blocks that become zero.
#[allow(clippy::too_many_arguments)]
fn merge<I: Index, T: Value, U: Value>(
    size: usize,
    cols: usize,
    ap: &[I],
    aj: &[I],
    a: &[T],
    bp: &[I],
    bj: &[I],
    b: &[T],
    op: impl Fn(T, T) -> U,
) -> Parts<I, U> {
    let rows = ap.len() - 1;
    let most = ap[rows].at() + bp[rows].at();
    let mut p = Vec::with_capacity(rows + 1);
    p.push(I::NIL);
    let sorted = ordered(ap, aj, true) && ordered(bp, bj, true);
    if sorted && size == 1 {
        let (mut j, mut x) = (vec![I::NIL; most], vec![U::ZERO; most]);
        let mut n = 0;
        // Without a branch: which entry comes next, and whether it is zero, are hard to foresee.
        let mut put = |n: &mut usize, col: I, v: U| {
            (j[*n], x[*n]) = (col, v);
            *n += usize::from(v.nonzero());
        };
        let (mut l, mut r) = (ap[0].at(), bp[0].at());
        for (v, w) in ap[1..].iter().zip(&bp[1..]) {
            let (left, right) = (v.at(), w.at());
            while l < left && r < right {
                let (c, d) = (aj[l], bj[r]);
                let u = if c <= d { a[l] } else { T::ZERO };
                let v = if d <= c { b[r] } else { T::ZERO };
                put(&mut n, if c <= d { c } else { d }, op(u, v));
                l += usize::from(c <= d);
                r += usize::from(d <= c);
            }
            for l in l..left {
                put(&mut n, aj[l], op(a[l], T::ZERO));
            }
            for r in r..right {
                put(&mut n, bj[r], op(T::ZERO, b[r]));
            }
            (l, r) = (left, right);
            p.push(I::of(n));
        }
        j.truncate(n);
        x.truncate(n);
        return (p, j, x);
    }
    let (mut j, mut x) = (Vec::with_capacity(most), Vec::with_capacity(most * size));
    // Appends the block of `left` and `right` at column `col` unless it is zero.
    let push =
        |j: &mut Vec<I>, x: &mut Vec<U>, col: usize, left: Option<&[T]>, right: Option<&[T]>| {
            let start = x.len();
            match (left, right) {
                (Some(l), Some(r)) => x.extend(l.iter().zip(r).map(|(&l, &r)| op(l, r))),
                (Some(l), None) => x.extend(l.iter().map(|&l| op(l, T::ZERO))),
                (None, Some(r)) => x.extend(r.iter().map(|&r| op(T::ZERO, r))),
                (None, None) => unreachable!("an entry comes from one of the two"),
            }
            match x[start..].iter().any(|v| v.nonzero()) {
                true => j.push(I::of(col)),
                false => x.truncate(start),
            }
        };
    fn block<T>(x: &[T], n: usize, size: usize) -> &[T] {
        &x[n * size..][..size]
    }
    if sorted {
        for i in 0..rows {
            let (mut n, mut m) = (row(ap, i), row(bp, i));
            loop {
                let l = (n.start < n.end).then(|| aj[n.start].at());
                let r = (m.start < m.end).then(|| bj[m.start].at());
                let Some(col) = l.into_iter().chain(r).min() else {
                    break;
                };
                let left = (l == Some(col)).then(|| block(a, n.next().expect("in this row"), size));
                let right =
                    (r == Some(col)).then(|| block(b, m.next().expect("in this row"), size));
                push(&mut j, &mut x, col, left, right);
            }
            p.push(I::of(j.len()));
        }
    } else {
        // Sum the duplicates of each row in two dense rows of blocks.
        let mut next = vec![UNSEEN; cols];
        let (mut left, mut right) = (vec![T::ZERO; cols * size], vec![T::ZERO; cols * size]);
        for i in 0..rows {
            let mut head = END;
            for (p, idx, data, dense) in [(ap, aj, a, &mut left), (bp, bj, b, &mut right)] {
                for n in row(p, i) {
                    let col = idx[n].at();
                    for (d, &v) in dense[col * size..][..size]
                        .iter_mut()
                        .zip(block(data, n, size))
                    {
                        *d = d.add(v);
                    }
                    if next[col] == UNSEEN {
                        next[col] = head;
                        head = col;
                    }
                }
            }
            while head != END {
                push(
                    &mut j,
                    &mut x,
                    head,
                    Some(block(&left, head, size)),
                    Some(block(&right, head, size)),
                );
                left[head * size..][..size].fill(T::ZERO);
                right[head * size..][..size].fill(T::ZERO);
                let col = head;
                head = next[col];
                next[col] = UNSEEN;
            }
            p.push(I::of(j.len()));
        }
    }
    (p, j, x)
}

/// The arrays of a CSR matrix from the coordinates of its entries, which are in range. The entries of a row keep their
/// order, duplicates included.
pub(super) fn compress<C: Copy, I: Index, T: Value>(
    rows: usize,
    (row, col): (&[C], &[C]),
    a: &[T],
    at: impl Fn(C) -> usize,
) -> Parts<I, T> {
    // Element `i + 1` is where the next entry of row `i` goes, and where the row ends once all are there.
    let mut ptr = vec![I::NIL; rows + 2];
    for &i in row {
        let n = &mut ptr[at(i) + 2];
        *n = I::of(n.at() + 1);
    }
    let mut sum = 0;
    for n in &mut ptr {
        sum += n.at();
        *n = I::of(sum);
    }
    let (mut j, mut x) = (vec![I::NIL; a.len()], vec![T::ZERO; a.len()]);
    for ((&i, &k), &v) in row.iter().zip(col).zip(a) {
        let to = &mut ptr[at(i) + 1];
        j[to.at()] = I::of(at(k));
        x[to.at()] = v;
        *to = I::of(to.at() + 1);
    }
    ptr.pop();
    (ptr, j, x)
}

/// The column pointer and row indices of the transposed structure, and where each entry comes from.
fn transpose_order<I: Index>(p: &[I], j: &[I], cols: usize) -> (Vec<I>, Vec<I>, Vec<usize>) {
    let nnz = p[p.len() - 1].at();
    let mut ptr = vec![0usize; cols + 1];
    for &c in &j[..nnz] {
        ptr[c.at() + 1] += 1;
    }
    for c in 0..cols {
        ptr[c + 1] += ptr[c];
    }
    let mut free = ptr.clone();
    let (mut rows, mut from) = (vec![I::NIL; nnz], vec![0; nnz]);
    for i in 0..p.len() - 1 {
        for n in row(p, i) {
            let to = &mut free[j[n].at()];
            rows[*to] = I::of(i);
            from[*to] = n;
            *to += 1;
        }
    }
    (ptr.into_iter().map(I::of).collect(), rows, from)
}

impl Compressed {
    /// A CSR matrix of `rows` by `cols` from its arrays, which are checked: the pointers must not decrease, and every
    /// column must be in range.
    pub fn new(
        rows: usize,
        cols: usize,
        indptr: &Array,
        indices: &Array,
        data: &Array,
    ) -> Result<Compressed> {
        Self::blocked(rows, cols, (1, 1), indptr, indices, data)
    }

    /// A block sparse row matrix of `rows` by `cols` in blocks of `block`, which must divide them.
    pub fn blocked(
        rows: usize,
        cols: usize,
        block: (usize, usize),
        indptr: &Array,
        indices: &Array,
        data: &Array,
    ) -> Result<Compressed> {
        let (r, c) = block;
        if r == 0 || c == 0 || !rows.is_multiple_of(r) || !cols.is_multiple_of(c) {
            return Err(invalid("invalid blocksize"));
        }
        let index = index_dtype(&[indptr, indices])?;
        let (indptr, indices) = (indptr.astype(index)?, indices.astype(index)?);
        let data = data.astype(value_dtype(&[data])?)?;
        let nnz = with_index!(index, I => {
            let (p, j) = (elements::<I>(&indptr)?, elements::<I>(&indices)?);
            let nnz = check_pointers(&p, rows / r, j.len().min(data.len() / (r * c)))?;
            check_range(&j[..nnz], cols / c)?;
            nnz
        });
        debug_assert!(nnz <= indices.len());
        Ok(Compressed {
            rows,
            cols,
            block,
            indptr,
            indices,
            data,
        })
    }

    /// The CSR matrix of `rows` by `cols` with the entries `data` at these rows and columns. Those of a row keep their order,
    /// duplicates included.
    pub fn from_coordinates(
        rows: usize,
        cols: usize,
        row: &Array,
        col: &Array,
        data: &Array,
    ) -> Result<Compressed> {
        let n = data.len();
        if data.ndim() != 1 || row.len() != n || col.len() != n {
            return Err(invalid("all index and data arrays must have the same size"));
        }
        let given = index_dtype(&[row, col])?;
        let index = i32::try_from(n.max(cols)).map_or(DType::I64, |_| given);
        with_index!(given, C => with_index!(index, I => with_value!(value_dtype(&[data])?, T => {
            let (row, col) = (elements::<C>(row)?, elements::<C>(col)?);
            check_range(&row, rows)?;
            check_range(&col, cols)?;
            let parts = compress::<C, I, T>(rows, (&row, &col), &elements::<T>(data)?, |i| i.at());
            Compressed::with(rows, cols, (1, 1), parts)
        })))
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    pub fn block(&self) -> (usize, usize) {
        self.block
    }

    /// Where each row of blocks starts, one more than there are rows; `int32` or `int64`.
    pub fn indptr(&self) -> &Array {
        &self.indptr
    }

    /// The column of each entry, of the dtype of [`indptr`](Self::indptr).
    pub fn indices(&self) -> &Array {
        &self.indices
    }

    pub fn data(&self) -> &Array {
        &self.data
    }

    /// The arrays, to keep.
    pub fn into_parts(self) -> (Array, Array, Array) {
        (self.indptr, self.indices, self.data)
    }

    fn block_rows(&self) -> usize {
        self.rows / self.block.0
    }

    fn block_cols(&self) -> usize {
        self.cols / self.block.1
    }

    /// The same matrix with indices of the dtype `index` and values of the dtype `value`.
    fn cast(&self, index: DType, value: DType) -> Result<Compressed> {
        Ok(Compressed {
            indptr: self.indptr.astype(index)?,
            indices: self.indices.astype(index)?,
            data: self.data.astype(value)?,
            ..*self
        })
    }

    /// A matrix of arrays that are known to be right.
    pub(super) fn with<I: Index, T: Value>(
        rows: usize,
        cols: usize,
        block: (usize, usize),
        (p, j, x): Parts<I, T>,
    ) -> Result<Compressed> {
        Ok(Compressed {
            rows,
            cols,
            block,
            indptr: array(p)?,
            indices: array(j)?,
            data: array(x)?,
        })
    }

    /// Whether the columns of every row are in order.
    pub fn has_sorted_indices(&self) -> Result<bool> {
        with_index!(self.indptr.dtype(), I => {
            Ok(ordered(&elements::<I>(&self.indptr)?, &elements::<I>(&self.indices)?, false))
        })
    }

    /// Whether the columns of every row are in order and there is none twice.
    pub fn has_canonical_format(&self) -> Result<bool> {
        with_index!(self.indptr.dtype(), I => {
            Ok(ordered(&elements::<I>(&self.indptr)?, &elements::<I>(&self.indices)?, true))
        })
    }

    fn dot_dense(&self, x: &Array, transpose: bool) -> Result<Array> {
        let (inner, outer) = match transpose {
            true => (self.rows, self.cols),
            false => (self.cols, self.rows),
        };
        let shape = x.shape();
        if !(1..=2).contains(&shape.len()) || shape[0] != inner {
            return Err(invalid("dimension mismatch"));
        }
        let k = shape.get(1).copied().unwrap_or(1);
        let out = if shape.len() == 1 {
            vec![outer]
        } else {
            vec![outer, k]
        };
        let dtype = value_dtype(&[&self.data, x])?;
        with_index!(self.indptr.dtype(), I => with_value!(dtype, T => {
            let (p, j) = (elements::<I>(&self.indptr)?, elements::<I>(&self.indices)?);
            let (a, x) = (elements::<T>(&self.data)?, elements::<T>(x)?);
            let mut y = vec![T::ZERO; outer * k];
            dot(self.block, &p, &j, &a, &x, &mut y, k, transpose);
            Array::from_vec(y, &out)
        }))
    }

    /// `A x` for a vector `x`, or for every column of a matrix `x`.
    pub fn matmul_dense(&self, x: &Array) -> Result<Array> {
        self.dot_dense(x, false)
    }

    /// `A^T x`: the product of the CSC matrix with these arrays.
    pub fn transpose_matmul_dense(&self, x: &Array) -> Result<Array> {
        self.dot_dense(x, true)
    }

    fn common(&self, other: &Compressed) -> Result<(Compressed, Compressed)> {
        let index = index_dtype(&[&self.indptr, &other.indptr])?;
        let value = value_dtype(&[&self.data, &other.data])?;
        Ok((self.cast(index, value)?, other.cast(index, value)?))
    }

    /// The number of entries, or blocks, of `self * other`.
    pub fn matmul_size(&self, other: &Compressed) -> Result<usize> {
        if self.block_cols() != other.block_rows() || self.block.1 != other.block.0 {
            return Err(invalid("dimension mismatch"));
        }
        let index = index_dtype(&[&self.indptr, &other.indptr])?;
        with_index!(index, I => {
            let (ap, aj) = (self.indptr.astype(index)?, self.indices.astype(index)?);
            let (bp, bj) = (other.indptr.astype(index)?, other.indices.astype(index)?);
            product_size(
                &elements::<I>(&ap)?, &elements::<I>(&aj)?,
                &elements::<I>(&bp)?, &elements::<I>(&bj)?,
                other.block_cols(),
            )
        })
    }

    /// The sparse product `self * other`. Its columns are not sorted; entries that sum to zero are left out unless
    /// there are blocks. The indices are `int64` if the entries are too many for `int32`.
    pub fn matmul(&self, other: &Compressed) -> Result<Compressed> {
        self.matmul_sized(other, self.matmul_size(other)?)
    }

    /// [`matmul`](Self::matmul) for who has called [`matmul_size`](Self::matmul_size) and has its result, `size`.
    pub fn matmul_sized(&self, other: &Compressed, size: usize) -> Result<Compressed> {
        if self.block_cols() != other.block_rows() || self.block.1 != other.block.0 {
            return Err(invalid("dimension mismatch"));
        }
        let (mut a, mut b) = self.common(other)?;
        if i32::try_from(size).is_err() {
            let value = a.data.dtype();
            (a, b) = (a.cast(DType::I64, value)?, b.cast(DType::I64, value)?);
        }
        let (rows, cols) = (a.rows, b.cols);
        let block = (a.block.0, b.block.1);
        with_index!(a.indptr.dtype(), I => with_value!(a.data.dtype(), T => {
            let (ap, aj, ax) = (elements::<I>(&a.indptr)?, elements::<I>(&a.indices)?, elements::<T>(&a.data)?);
            let (bp, bj, bx) = (elements::<I>(&b.indptr)?, elements::<I>(&b.indices)?, elements::<T>(&b.data)?);
            let parts = match (block, a.block.1) {
                ((1, 1), 1) => product(&ap, &aj, &ax, &bp, &bj, &bx, b.block_cols(), size),
                ((r, c), n) => block_product((r, n, c), &ap, &aj, &ax, &bp, &bj, &bx, b.block_cols(), size),
            };
            Compressed::with(rows, cols, block, parts)
        }))
    }

    /// `op` of the entries of two matrices of one shape and block size, without those that become zero.
    ///
    /// The result is sorted if both matrices are free of duplicates and sorted; else its columns come in any order.
    pub fn binop(&self, other: &Compressed, op: BinOp) -> Result<Compressed> {
        if self.shape() != other.shape() || self.block != other.block {
            return Err(invalid("inconsistent shapes"));
        }
        let (a, b) = self.common(other)?;
        let (rows, cols, block, size) = (a.rows, a.cols, a.block, a.block.0 * a.block.1);
        with_index!(a.indptr.dtype(), I => with_value!(a.data.dtype(), T => {
            let (ap, aj, ax) = (elements::<I>(&a.indptr)?, elements::<I>(&a.indices)?, elements::<T>(&a.data)?);
            let (bp, bj, bx) = (elements::<I>(&b.indptr)?, elements::<I>(&b.indices)?, elements::<T>(&b.data)?);
            macro_rules! merged {
                ($f:expr) => {
                    Compressed::with(rows, cols, block, merge(size, a.block_cols(), &ap, &aj, &ax, &bp, &bj, &bx, $f))
                };
            }
            let flag = |x: bool| RawBool(u8::from(x));
            match op {
                BinOp::Add => merged!(|a: T, b: T| a.add(b)),
                BinOp::Sub => merged!(|a: T, b: T| a.sub(b)),
                BinOp::Mul => merged!(|a: T, b: T| a.mul(b)),
                BinOp::Div => merged!(|a: T, b: T| a.div(b)),
                BinOp::Max => merged!(|a: T, b: T| if a.lt(b) { b } else { a }),
                BinOp::Min => merged!(|a: T, b: T| if b.lt(a) { b } else { a }),
                BinOp::Ne => merged!(|a: T, b: T| flag(!a.eq(b))),
                BinOp::Lt => merged!(|a: T, b: T| flag(a.lt(b))),
                BinOp::Gt => merged!(|a: T, b: T| flag(b.lt(a))),
                BinOp::Le => merged!(|a: T, b: T| flag(a.le(b))),
                BinOp::Ge => merged!(|a: T, b: T| flag(b.le(a))),
            }
        }))
    }

    /// The matrix with the entries of every row in the order of their columns.
    pub fn sort_indices(&self) -> Result<Compressed> {
        let size = self.block.0 * self.block.1;
        with_index!(self.indptr.dtype(), I => with_value!(self.data.dtype(), T => {
            let p = elements::<I>(&self.indptr)?;
            let mut j = elements::<I>(&self.indices)?.into_owned();
            let a = elements::<T>(&self.data)?;
            let mut x = a.to_vec();
            let mut entries: Vec<(I, usize)> = Vec::new();
            for i in 0..p.len() - 1 {
                entries.clear();
                entries.extend(row(&p, i).map(|n| (j[n], n)));
                entries.sort_by_key(|e| e.0);
                for (n, &(col, from)) in row(&p, i).zip(&entries) {
                    j[n] = col;
                    x[n * size..][..size].copy_from_slice(&a[from * size..][..size]);
                }
            }
            Compressed::with(self.rows, self.cols, self.block, (p.into_owned(), j, x))
        }))
    }

    /// The matrix with entries in the same column of a row added up. The columns must be sorted.
    pub fn sum_duplicates(&self) -> Result<Compressed> {
        let size = self.block.0 * self.block.1;
        with_index!(self.indptr.dtype(), I => with_value!(self.data.dtype(), T => {
            let (p, j, a) = (elements::<I>(&self.indptr)?, elements::<I>(&self.indices)?, elements::<T>(&self.data)?);
            let (mut q, mut k, mut x) = (vec![I::NIL], Vec::<I>::new(), Vec::<T>::new());
            for i in 0..p.len() - 1 {
                let start = k.len();
                for n in row(&p, i) {
                    let block = &a[n * size..][..size];
                    if k.len() > start && k[k.len() - 1] == j[n] {
                        let last = x.len() - size;
                        for (s, &v) in x[last..].iter_mut().zip(block) {
                            *s = s.add(v);
                        }
                    } else {
                        k.push(j[n]);
                        x.extend_from_slice(block);
                    }
                }
                q.push(I::of(k.len()));
            }
            Compressed::with(self.rows, self.cols, self.block, (q, k, x))
        }))
    }

    /// The matrix without the entries, or blocks, that are zero.
    pub fn eliminate_zeros(&self) -> Result<Compressed> {
        let size = self.block.0 * self.block.1;
        with_index!(self.indptr.dtype(), I => with_value!(self.data.dtype(), T => {
            let (p, j, a) = (elements::<I>(&self.indptr)?, elements::<I>(&self.indices)?, elements::<T>(&self.data)?);
            if size == 1 {
                // Each entry is stored, and the next one takes its place if it is 0.
                let (mut q, mut kept) = (Vec::with_capacity(p.len()), 0);
                q.push(I::NIL);
                let (mut k, mut x) = (vec![I::NIL; j.len()], vec![T::ZERO; j.len()]);
                for i in 0..p.len() - 1 {
                    let row = row(&p, i);
                    for (&j, &a) in j[row.clone()].iter().zip(&a[row]) {
                        (k[kept], x[kept]) = (j, a);
                        kept += usize::from(a.nonzero());
                    }
                    q.push(I::of(kept));
                }
                k.truncate(kept);
                x.truncate(kept);
                return Compressed::with(self.rows, self.cols, self.block, (q, k, x));
            }
            let (mut q, mut k, mut x) = (vec![I::NIL], Vec::<I>::new(), Vec::<T>::new());
            for i in 0..p.len() - 1 {
                for n in row(&p, i) {
                    let block = &a[n * size..][..size];
                    if block.iter().any(|v| v.nonzero()) {
                        k.push(j[n]);
                        x.extend_from_slice(block);
                    }
                }
                q.push(I::of(k.len()));
            }
            Compressed::with(self.rows, self.cols, self.block, (q, k, x))
        }))
    }

    /// The transpose, also in compressed rows with sorted columns: equally, the CSC arrays of this matrix.
    pub fn transposed(&self) -> Result<Compressed> {
        let (r, c) = self.block;
        with_index!(self.indptr.dtype(), I => with_value!(self.data.dtype(), T => {
            let (p, j, a) = (elements::<I>(&self.indptr)?, elements::<I>(&self.indices)?, elements::<T>(&self.data)?);
            let (q, rows, from) = transpose_order(&p, &j, self.block_cols());
            let x = match r * c {
                1 => from.iter().map(|&n| a[n]).collect(),
                size => {
                    let mut x = Vec::with_capacity(from.len() * size);
                    for &n in &from {
                        for u in 0..c {
                            x.extend((0..r).map(|v| a[n * size + v * c + u]));
                        }
                    }
                    x
                }
            };
            Compressed::with(self.cols, self.rows, (c, r), (q, rows, x))
        }))
    }

    /// The dense matrix, of shape `(rows, cols)`.
    pub fn to_dense(&self) -> Result<Array> {
        let (r, c) = self.block;
        let len = self.rows.checked_mul(self.cols).ok_or(Error::Overflow)?;
        with_index!(self.indptr.dtype(), I => with_value!(self.data.dtype(), T => {
            let (p, j, a) = (elements::<I>(&self.indptr)?, elements::<I>(&self.indices)?, elements::<T>(&self.data)?);
            let mut y = vec![T::ZERO; len];
            for i in 0..p.len() - 1 {
                for n in row(&p, i) {
                    let col = j[n].at() * c;
                    for u in 0..r {
                        let to = &mut y[(i * r + u) * self.cols + col..][..c];
                        for (y, &v) in to.iter_mut().zip(&a[n * r * c + u * c..][..c]) {
                            *y = y.add(v);
                        }
                    }
                }
            }
            Array::from_vec(y, &[self.rows, self.cols])
        }))
    }

    /// The `k`-th diagonal, above the main one for positive `k`.
    pub fn diagonal(&self, k: i64) -> Result<Array> {
        let (r, c) = self.block;
        let first_row = usize::try_from(-k).unwrap_or(0);
        let first_col = usize::try_from(k).unwrap_or(0);
        let len = self
            .rows
            .saturating_sub(first_row)
            .min(self.cols.saturating_sub(first_col));
        with_index!(self.indptr.dtype(), I => with_value!(self.data.dtype(), T => {
            let (p, j, a) = (elements::<I>(&self.indptr)?, elements::<I>(&self.indices)?, elements::<T>(&self.data)?);
            if (r, c) == (1, 1) {
                let rows = p.get(first_row..).unwrap_or(&[]).windows(2).take(len);
                return array(rows.enumerate().map(|(i, w)| {
                    let (row, col) = (w[0].at()..w[1].at(), I::of(first_col + i));
                    (j[row.clone()].iter().zip(&a[row]))
                        .fold(<T as Value>::ZERO, |s, (&j, &a)| if j == col { s.add(a) } else { s })
                }).collect());
            }
            let y: Vec<T> = (0..len)
                .map(|i| {
                    let (at_row, at_col) = (first_row + i, first_col + i);
                    row(&p, at_row / r)
                        .filter(|&n| j[n].at() == at_col / c)
                        .fold(T::ZERO, |s, n| s.add(a[n * r * c + (at_row % r) * c + at_col % c]))
                })
                .collect();
            array(y)
        }))
    }

    fn unblocked_only(&self) -> Result<()> {
        match self.block {
            (1, 1) => Ok(()),
            _ => Err(invalid("not supported for blocks")),
        }
    }

    /// The rows `r0..r1` and columns `c0..c1`.
    pub fn submatrix(&self, r0: usize, r1: usize, c0: usize, c1: usize) -> Result<Compressed> {
        self.unblocked_only()?;
        if r0 > r1 || r1 > self.rows || c0 > c1 || c1 > self.cols {
            return Err(invalid("index out of bounds"));
        }
        with_index!(self.indptr.dtype(), I => with_value!(self.data.dtype(), T => {
            let (p, j, a) = (elements::<I>(&self.indptr)?, elements::<I>(&self.indices)?, elements::<T>(&self.data)?);
            let (mut q, mut k, mut x) = (vec![I::NIL], Vec::<I>::new(), Vec::<T>::new());
            for i in r0..r1 {
                if (c0, c1) == (0, self.cols) {
                    k.extend_from_slice(&j[row(&p, i)]);
                    x.extend_from_slice(&a[row(&p, i)]);
                } else {
                    for n in row(&p, i) {
                        if (c0..c1).contains(&j[n].at()) {
                            k.push(I::of(j[n].at() - c0));
                            x.push(a[n]);
                        }
                    }
                }
                q.push(I::of(k.len()));
            }
            Compressed::with(r1 - r0, c1 - c0, (1, 1), (q, k, x))
        }))
    }

    /// The rows of `rows`, in that order.
    pub fn select_rows(&self, rows: &Array) -> Result<Compressed> {
        self.unblocked_only()?;
        let index = self.indptr.dtype();
        with_index!(index, I => with_value!(self.data.dtype(), T => {
            let (p, j, a) = (elements::<I>(&self.indptr)?, elements::<I>(&self.indices)?, elements::<T>(&self.data)?);
            let rows = wrapped(&elements::<i64>(rows)?, self.rows)?;
            let (mut q, mut k, mut x) = (vec![I::NIL], Vec::<I>::new(), Vec::<T>::new());
            for &i in &rows {
                k.extend_from_slice(&j[row(&p, i)]);
                x.extend_from_slice(&a[row(&p, i)]);
                q.push(I::of(k.len()));
            }
            Compressed::with(rows.len(), self.cols, (1, 1), (q, k, x))
        }))
    }

    /// The columns of `cols`, which may repeat, in that order.
    pub fn select_columns(&self, cols: &Array) -> Result<Compressed> {
        self.unblocked_only()?;
        with_index!(self.indptr.dtype(), I => with_value!(self.data.dtype(), T => {
            let (p, j, a) = (elements::<I>(&self.indptr)?, elements::<I>(&self.indices)?, elements::<T>(&self.data)?);
            let cols = wrapped(&elements::<i64>(cols)?, self.cols)?;
            // For each old column, the new columns that take it.
            let mut order: Vec<usize> = (0..cols.len()).collect();
            order.sort_by_key(|&k| cols[k]);
            let mut start = vec![0usize; self.cols + 1];
            for &c in &cols {
                start[c + 1] += 1;
            }
            for c in 0..self.cols {
                start[c + 1] += start[c];
            }
            let (mut q, mut k, mut x) = (vec![I::NIL], Vec::<I>::new(), Vec::<T>::new());
            for i in 0..self.rows {
                for n in row(&p, i) {
                    for &new in &order[start[j[n].at()]..start[j[n].at() + 1]] {
                        k.push(I::of(new));
                        x.push(a[n]);
                    }
                }
                q.push(I::of(k.len()));
            }
            Compressed::with(self.rows, cols.len(), (1, 1), (q, k, x))
        }))
    }

    /// For each of the points `(i[n], j[n])`, where negative indices count from the end, the positions of its entries.
    fn samples<I: Index>(
        &self,
        p: &[I],
        j: &[I],
        i: &Array,
        k: &Array,
        mut found: impl FnMut(usize, usize),
    ) -> Result<usize> {
        self.unblocked_only()?;
        let i = wrapped(&elements::<i64>(i)?, self.rows)?;
        let k = wrapped(&elements::<i64>(k)?, self.cols)?;
        if i.len() != k.len() {
            return Err(invalid("row and column indices differ in number"));
        }
        let search = i.len() > p[self.rows].at() / 10 && ordered(p, j, true);
        for (s, (&i, &k)) in i.iter().zip(&k).enumerate() {
            let at = row(p, i);
            if search {
                if let Ok(n) = j[at.clone()].binary_search(&I::of(k)) {
                    found(s, at.start + n);
                }
            } else {
                for n in at {
                    if j[n].at() == k {
                        found(s, n);
                    }
                }
            }
        }
        Ok(i.len())
    }

    /// The values at the points `(i[n], j[n])`.
    pub fn sample_values(&self, i: &Array, j: &Array) -> Result<Array> {
        with_index!(self.indptr.dtype(), I => with_value!(self.data.dtype(), T => {
            let (p, col, a) = (elements::<I>(&self.indptr)?, elements::<I>(&self.indices)?, elements::<T>(&self.data)?);
            let mut y = vec![T::ZERO; i.len()];
            self.samples(&p, &col, i, j, |s, n| y[s] = y[s].add(a[n]))?;
            array(y)
        }))
    }

    /// Where the entries of the points `(i[n], j[n])` are stored, `-1` for those that have none; `None` if one of the
    /// points has more than one entry.
    pub fn sample_offsets(&self, i: &Array, j: &Array) -> Result<Option<Array>> {
        with_index!(self.indptr.dtype(), I => {
            let (p, col) = (elements::<I>(&self.indptr)?, elements::<I>(&self.indices)?);
            let mut y = vec![I::signed(-1); i.len()];
            let mut twice = false;
            self.samples(&p, &col, i, j, |s, n| {
                twice |= y[s] != I::signed(-1);
                y[s] = I::of(n);
            })?;
            Ok(match twice {
                true => None,
                false => Some(array(y)?),
            })
        })
    }

    /// How many blocks of `block` hold entries.
    pub fn count_blocks(&self, block: (usize, usize)) -> Result<usize> {
        self.unblocked_only()?;
        let (r, c) = block;
        if r == 0 || c == 0 {
            return Err(invalid("invalid blocksize"));
        }
        with_index!(self.indptr.dtype(), I => {
            let (p, j) = (elements::<I>(&self.indptr)?, elements::<I>(&self.indices)?);
            let mut seen = vec![usize::MAX; self.cols / c + 1];
            let mut count = 0;
            for i in 0..self.rows {
                for n in row(&p, i) {
                    let at = &mut seen[j[n].at() / c];
                    if *at != i / r {
                        *at = i / r;
                        count += 1;
                    }
                }
            }
            Ok(count)
        })
    }

    /// The matrix in blocks of `block`, which must divide its shape.
    pub fn to_blocks(&self, block: (usize, usize)) -> Result<Compressed> {
        self.unblocked_only()?;
        let (r, c) = block;
        if r == 0 || c == 0 || !self.rows.is_multiple_of(r) || !self.cols.is_multiple_of(c) {
            return Err(invalid("invalid blocksize"));
        }
        with_index!(self.indptr.dtype(), I => with_value!(self.data.dtype(), T => {
            let (p, j, a) = (elements::<I>(&self.indptr)?, elements::<I>(&self.indices)?, elements::<T>(&self.data)?);
            let mut at = vec![UNSEEN; self.cols / c];
            let (mut q, mut k, mut x) = (vec![I::NIL], Vec::<I>::new(), Vec::<T>::new());
            for brow in 0..self.rows / r {
                let start = k.len();
                for u in 0..r {
                    for n in row(&p, brow * r + u) {
                        let col = j[n].at();
                        let block = &mut at[col / c];
                        if *block == UNSEEN {
                            *block = k.len();
                            k.push(I::of(col / c));
                            x.resize(x.len() + r * c, T::ZERO);
                        }
                        let to = &mut x[*block * r * c + u * c + col % c];
                        *to = to.add(a[n]);
                    }
                }
                for &b in &k[start..] {
                    at[b.at()] = UNSEEN;
                }
                q.push(I::of(k.len()));
            }
            Compressed::with(self.rows, self.cols, block, (q, k, x))
        }))
    }

    /// The matrix entry by entry: CSR from block sparse rows, zeros in the blocks included.
    pub fn unblocked(&self) -> Result<Compressed> {
        let (r, c) = self.block;
        let nnz = with_index!(self.indptr.dtype(), I => elements::<I>(&self.indptr)?[self.block_rows()].at());
        let index = match i32::try_from((nnz * r * c).max(self.cols)) {
            Ok(_) => self.indptr.dtype(),
            Err(_) => DType::I64,
        };
        let a = self.cast(index, self.data.dtype())?;
        with_index!(index, I => with_value!(a.data.dtype(), T => {
            let (p, j, v) = (elements::<I>(&a.indptr)?, elements::<I>(&a.indices)?, elements::<T>(&a.data)?);
            let (mut q, mut k, mut x) = (vec![I::NIL], Vec::<I>::new(), Vec::<T>::new());
            for brow in 0..p.len() - 1 {
                for u in 0..r {
                    for n in row(&p, brow) {
                        k.extend((0..c).map(|w| I::of(j[n].at() * c + w)));
                        x.extend_from_slice(&v[n * r * c + u * c..][..c]);
                    }
                    q.push(I::of(k.len()));
                }
            }
            Compressed::with(a.rows, a.cols, (1, 1), (q, k, x))
        }))
    }

    /// CSR matrices of as many rows side by side.
    pub fn hstack(blocks: &[Compressed]) -> Result<Compressed> {
        let Some(first) = blocks.first() else {
            return Err(invalid("no matrices to stack"));
        };
        let rows = first.rows;
        if blocks.iter().any(|b| b.rows != rows || b.block != (1, 1)) {
            return Err(invalid("incompatible dimensions"));
        }
        let cols = blocks.iter().map(|b| b.cols).sum();
        let entries: usize = blocks.iter().map(|b| b.indices.len()).sum();
        let mut index = index_dtype(&blocks.iter().map(|b| &b.indptr).collect::<Vec<_>>())?;
        if i32::try_from(entries.max(cols)).is_err() {
            index = DType::I64;
        }
        let value = value_dtype(&blocks.iter().map(|b| &b.data).collect::<Vec<_>>())?;
        let blocks = blocks
            .iter()
            .map(|b| b.cast(index, value))
            .collect::<Result<Vec<_>>>()?;
        with_index!(index, I => with_value!(value, T => {
            let parts = blocks
                .iter()
                .map(|b| Ok((elements::<I>(&b.indptr)?, elements::<I>(&b.indices)?, elements::<T>(&b.data)?)))
                .collect::<Result<Vec<_>>>()?;
            let (mut q, mut k, mut x) =
                (Vec::with_capacity(rows + 1), Vec::<I>::with_capacity(entries), Vec::<T>::with_capacity(entries));
            q.push(I::NIL);
            for i in 0..rows {
                let mut offset = 0;
                for ((p, j, a), b) in parts.iter().zip(&blocks) {
                    k.extend(j[row(p, i)].iter().map(|&c| I::of(c.at() + offset)));
                    x.extend_from_slice(&a[row(p, i)]);
                    offset += b.cols;
                }
                q.push(I::of(k.len()));
            }
            Compressed::with(rows, cols, (1, 1), (q, k, x))
        }))
    }
}

/// The row of every entry of the matrix with the row pointer `indptr`.
pub fn expand_pointers(indptr: &Array) -> Result<Array> {
    with_index!(index_dtype(&[indptr])?, I => {
        let p = elements::<I>(indptr)?;
        let rows = p.len().checked_sub(1).ok_or_else(|| invalid("index pointer is empty"))?;
        let nnz = check_pointers(&p, rows, usize::MAX)?;
        let mut out = Vec::with_capacity(nnz);
        for i in 0..rows {
            out.resize(p[i + 1].at(), I::of(i));
        }
        array(out)
    })
}
