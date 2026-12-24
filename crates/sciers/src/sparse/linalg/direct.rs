//! Direct solvers of `scipy.sparse.linalg`: sparse LU with partial pivoting, complete ([`SparseLu`], SciPy's `splu`) or
//! incomplete (`spilu`), and triangular solves ([`solve_triangular`]).
//!
//! The LU is the left-looking algorithm of J. R. Gilbert and T. Peierls ("Sparse partial pivoting in time proportional
//! to arithmetic operations", SIAM J. Sci. Stat. Comput. 9, 1988), with the symmetric pruning of S. C. Eisenstat and
//! J. W. H. Liu (1992) and, for the incomplete one, the two dropping rules of Y. Saad's ILUT (1994). The columns are
//! ordered by faer's COLAMD and AMD.
//!
//! ```
//! use sciers::{Array, sparse::Compressed, sparse::linalg::{LuOptions, SparseLu, Trans}};
//!
//! // [[4, 1], [2, 3]]
//! let indptr = Array::from_vec(vec![0_i32, 2, 4], &[3])?;
//! let indices = Array::from_vec(vec![0_i32, 1, 0, 1], &[4])?;
//! let data = Array::from_vec(vec![4.0_f64, 1.0, 2.0, 3.0], &[4])?;
//! let a = Compressed::new(2, 2, &indptr, &indices, &data)?;
//! let lu = SparseLu::new(&a, &LuOptions::default())?;
//! let b = Array::from_vec(vec![5.0_f64, 5.0], &[2])?;
//! assert_eq!(lu.solve(&b, Trans::No)?.to_vec::<f64>(), Some(vec![1.0, 1.0]));
//! # Ok::<(), sciers::Error>(())
//! ```

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::sparse::SymbolicSparseColMatRef;
use faer::sparse::linalg::{amd, colamd};
use numers::{Array, Complex, DType, Error, RawBool, Result, promote_types};

use super::super::Compressed;
use super::super::value::{Value, array, elements, value_dtype};

/// What the pivoting and dropping need beyond the arithmetic of the sparse kernels.
trait Scalar: Value {
    const ONE: Self;
    /// The size of a pivot: the modulus, or `|re| + |im|` of a complex number, as in SuperLU.
    fn size(self) -> f64;
    fn conj(self) -> Self;
    fn wrap(f: Factors<Self>) -> Typed;
}

macro_rules! scalar {
    ($($t:ty => $real:ident, $complex:ident);*) => {$(
        impl Scalar for $t {
            const ONE: Self = 1.0;
            #[inline]
            fn size(self) -> f64 {
                f64::from(self).abs()
            }
            #[inline]
            fn conj(self) -> Self {
                self
            }
            fn wrap(f: Factors<Self>) -> Typed {
                Typed::$real(f)
            }
        }

        impl Scalar for Complex<$t> {
            const ONE: Self = Complex::new(1.0, 0.0);
            #[inline]
            fn size(self) -> f64 {
                f64::from(self.re).abs() + f64::from(self.im).abs()
            }
            #[inline]
            fn conj(self) -> Self {
                Complex::new(self.re, -self.im)
            }
            fn wrap(f: Factors<Self>) -> Typed {
                Typed::$complex(f)
            }
        }
    )*};
}
scalar!(f32 => F32, C64; f64 => F64, C128);

/// Runs `$body` with `$T` as the element type of `$d`, one of the four dtypes of [`float_dtype`].
macro_rules! with_float {
    ($d:expr, $T:ident => $body:expr) => {
        match $d {
            DType::F32 => {
                type $T = f32;
                $body
            }
            DType::F64 => {
                type $T = f64;
                $body
            }
            DType::C64 => {
                type $T = Complex<f32>;
                $body
            }
            _ => {
                type $T = Complex<f64>;
                $body
            }
        }
    };
}

/// The dtype to compute in: `float32`, `float64` or a complex one that holds all of `arrays`.
fn float_dtype(arrays: &[&Array]) -> Result<DType> {
    promote_types(value_dtype(arrays)?, DType::F32)
}

/// The order in which the columns are eliminated, chosen to keep the factors sparse.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ColumnOrder {
    /// As they are.
    Natural,
    /// Minimum degree on the pattern of `A^T A`.
    MmdAtA,
    /// Minimum degree on the pattern of `A^T + A`, for matrices of symmetric structure.
    MmdAtPlusA,
    /// Approximate minimum degree of the columns.
    #[default]
    Colamd,
}

/// What an incomplete LU leaves out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dropping {
    /// Entries of `U` below `tol` times the largest of their column of `A`, and of `L` below `tol`, are dropped.
    pub tol: f64,
    /// How many times the entries of `A` the factors may have.
    pub fill_factor: f64,
    /// Whether `fill_factor` bounds each column.
    pub per_column: bool,
    /// Whether `fill_factor` bounds all the columns up to each one together.
    pub in_total: bool,
}

/// The options of a factorization; the default is that of SciPy's `splu`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LuOptions {
    pub column_order: ColumnOrder,
    /// The diagonal entry is the pivot if it is at least this times the largest of its column: 1 is partial pivoting,
    /// 0 always takes a diagonal entry that is not zero.
    pub diag_pivot_thresh: f64,
    /// `None` for the complete factorization.
    pub drop: Option<Dropping>,
}

impl Default for LuOptions {
    fn default() -> Self {
        LuOptions {
            column_order: ColumnOrder::Colamd,
            diag_pivot_thresh: 1.0,
            drop: None,
        }
    }
}

/// Which system [`SparseLu::solve`] solves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trans {
    /// `A x = b`.
    No,
    /// `A^T x = b`.
    Transpose,
    /// `A^H x = b`.
    Adjoint,
}

/// A triangular factor in compressed columns. The diagonal entry is the first of a column of `L` and the last of one of
/// `U`.
struct Factor<T> {
    ptr: Vec<usize>,
    idx: Vec<u32>,
    val: Vec<T>,
}

impl<T: Scalar> Factor<T> {
    fn new(n: usize) -> Self {
        let mut ptr = Vec::with_capacity(n + 1);
        ptr.push(0);
        Factor {
            ptr,
            idx: Vec::new(),
            val: Vec::new(),
        }
    }

    fn push(&mut self, row: usize, value: T) {
        self.idx.push(row as u32);
        self.val.push(value);
    }

    fn close(&mut self) {
        self.ptr.push(self.idx.len());
    }

    fn column(&self, j: usize) -> (&[u32], &[T]) {
        let range = self.ptr[j]..self.ptr[j + 1];
        (&self.idx[range.clone()], &self.val[range])
    }

    /// The columns as the rows of a CSR matrix, without zeros and with the indices in order.
    fn export(&self, n: usize) -> Result<Compressed> {
        let mut ptr = vec![0_usize];
        let (mut idx, mut val) = (Vec::new(), Vec::new());
        let mut column = Vec::new();
        for j in 0..n {
            let (i, v) = self.column(j);
            column.clear();
            column.extend(
                i.iter()
                    .zip(v)
                    .filter(|(_, v)| v.nonzero())
                    .map(|(&i, &v)| (i, v)),
            );
            column.sort_unstable_by_key(|&(i, _)| i);
            idx.extend(column.iter().map(|&(i, _)| i));
            val.extend(column.iter().map(|&(_, v)| v));
            ptr.push(idx.len());
        }
        if idx.len() <= i32::MAX as usize {
            let ptr: Vec<i32> = ptr.iter().map(|&p| p as i32).collect();
            let idx: Vec<i32> = idx.iter().map(|&i| i as i32).collect();
            Compressed::with(n, n, (1, 1), (ptr, idx, val))
        } else {
            let ptr: Vec<i64> = ptr.iter().map(|&p| p as i64).collect();
            let idx: Vec<i64> = idx.iter().map(|&i| i64::from(i)).collect();
            Compressed::with(n, n, (1, 1), (ptr, idx, val))
        }
    }
}

/// `L` and `U` of `Pr A Pc`.
struct Factors<T> {
    l: Factor<T>,
    u: Factor<T>,
}

const NONE: usize = usize::MAX;

/// Factorizes the matrix whose column `j` is row `j` of `(ptr, row, val)`, taking the columns in the order of `q`.
/// Gives the factors and the position of each row of `A` among the pivots.
fn factorize<T: Scalar>(
    ptr: &[usize],
    row: &[usize],
    val: &[T],
    q: &[usize],
    options: &LuOptions,
) -> Result<(Factors<T>, Vec<usize>)> {
    let n = q.len();
    let (mut l, mut u) = (Factor::<T>::new(n), Factor::<T>::new(n));
    // Rows keep their numbers in `L` until the end; `pivot[i]` is the column whose pivot row `i` is.
    let mut pivot = vec![NONE; n];
    let mut x = vec![T::ZERO; n];
    let mut seen = vec![NONE; n];
    // Where the depth-first search of a column of `L` ends: symmetric pruning moves the rest behind.
    let mut end = Vec::<usize>::with_capacity(n);
    let mut pruned = vec![false; n];
    let (mut stack, mut order) = (Vec::<(usize, usize)>::new(), Vec::<usize>::new());
    // The candidates of an incomplete column: how large, whether of `U`, row, value.
    let mut kept = Vec::<(f64, bool, usize, T)>::new();
    let mut entries = 0usize;

    for j in 0..n {
        let col = q[j];
        let a = ptr[col]..ptr[col + 1];

        // The rows that column j of L and U can have: those reached from the rows of A through the graph of L.
        order.clear();
        let first = |i: usize| match pivot[i] {
            NONE => 0,
            k => l.ptr[k] + 1,
        };
        for &r in &row[a.clone()] {
            if seen[r] == j {
                continue;
            }
            seen[r] = j;
            stack.push((r, first(r)));
            'search: while let Some(top) = stack.last_mut() {
                let (i, mut next) = *top;
                if pivot[i] != NONE {
                    while next < end[pivot[i]] {
                        let child = l.idx[next] as usize;
                        next += 1;
                        if seen[child] != j {
                            seen[child] = j;
                            top.1 = next;
                            stack.push((child, first(child)));
                            continue 'search;
                        }
                    }
                }
                order.push(i);
                stack.pop();
            }
        }

        // x = L \ A[:, col], in the topological order that the search found backwards.
        for p in a.clone() {
            x[row[p]] = x[row[p]].add(val[p]);
        }
        for &i in order.iter().rev() {
            let xi = x[i];
            if pivot[i] == NONE || !xi.nonzero() {
                continue;
            }
            let (rows, values) = l.column(pivot[i]);
            for (&r, &v) in rows[1..].iter().zip(&values[1..]) {
                let y = &mut x[r as usize];
                *y = y.sub(v.mul(xi));
            }
        }

        // The pivot: the diagonal if it is large enough, else the largest.
        let (mut at, mut largest) = (NONE, 0.0);
        for &i in &order {
            if pivot[i] == NONE && x[i].size() > largest {
                (at, largest) = (i, x[i].size());
            }
        }
        if at == NONE {
            return Err(Error::Runtime("Factor is exactly singular".into()));
        }
        if pivot[col] == NONE && seen[col] == j {
            let size = x[col].size();
            if size != 0.0 && size >= options.diag_pivot_thresh * largest {
                at = col;
            }
        }
        let diag = x[at];

        match options.drop {
            None => {
                for &i in &order {
                    if pivot[i] != NONE {
                        u.push(pivot[i], x[i]);
                    }
                }
                u.push(j, diag);
                l.push(at, T::ONE);
                for &i in &order {
                    if pivot[i] == NONE && i != at {
                        l.push(i, x[i].div(diag));
                    }
                }
            }
            Some(drop) => {
                let scale = val[a.clone()].iter().fold(0.0_f64, |m, v| m.max(v.size()));
                kept.clear();
                for &i in &order {
                    if i == at {
                        continue;
                    }
                    let upper = pivot[i] != NONE;
                    let (value, size) = if upper {
                        (x[i], x[i].size() / scale)
                    } else {
                        let v = x[i].div(diag);
                        (v, v.size())
                    };
                    if size >= drop.tol && value.nonzero() {
                        kept.push((size, upper, i, value));
                    }
                }
                // The diagonals are always there, so the budget is for the rest.
                let mut budget = usize::MAX;
                if drop.per_column {
                    budget = (drop.fill_factor * a.len() as f64) as usize;
                }
                if drop.in_total {
                    let total = (drop.fill_factor * (entries + a.len()) as f64) as usize;
                    budget = budget.min(total.saturating_sub(l.idx.len() + u.idx.len() + 1));
                }
                if kept.len() > budget {
                    kept.select_nth_unstable_by(budget, |a, b| b.0.total_cmp(&a.0));
                    kept.truncate(budget);
                }
                for &(_, upper, i, v) in &kept {
                    if upper {
                        u.push(pivot[i], v);
                    }
                }
                u.push(j, diag);
                l.push(at, T::ONE);
                for &(_, upper, i, v) in &kept {
                    if !upper {
                        l.push(i, v);
                    }
                }
            }
        }
        entries += a.len();
        l.close();
        u.close();
        end.push(l.idx.len());
        pivot[at] = j;
        for &i in &order {
            x[i] = T::ZERO;
        }

        // Symmetric pruning: where U[k, j] and L[at, k] are both there, the search through column k need only go to
        // the rows that are pivots by now, as it reaches the others through column j. Dropping breaks that.
        if options.drop.is_none() {
            let (above, _) = u.column(j);
            for &k in &above[..above.len() - 1] {
                let k = k as usize;
                let (start, stop) = (l.ptr[k] + 1, l.ptr[k + 1]);
                if pruned[k] || !l.idx[start..stop].contains(&(at as u32)) {
                    continue;
                }
                let mut front = start;
                for p in start..stop {
                    if pivot[l.idx[p] as usize] != NONE {
                        l.idx.swap(front, p);
                        l.val.swap(front, p);
                        front += 1;
                    }
                }
                end[k] = front;
                pruned[k] = true;
            }
        }
    }
    for i in &mut l.idx {
        *i = pivot[*i as usize] as u32;
    }
    Ok((Factors { l, u }, pivot))
}

/// Takes `v * top` from row `i` of the `top.len()` columns of `y`, for each entry `(i, v)`.
#[inline]
fn subtract<T: Scalar>(y: &mut [T], i: &[u32], v: &[T], top: &[T]) {
    if let [t] = *top {
        if t.nonzero() {
            for (&i, &v) in i.iter().zip(v) {
                let y = &mut y[i as usize];
                *y = y.sub(v.mul(t));
            }
        }
        return;
    }
    let k = top.len();
    for (&i, &v) in i.iter().zip(v) {
        for (y, &t) in y[i as usize * k..][..k].iter_mut().zip(top) {
            *y = y.sub(v.mul(t));
        }
    }
}

impl<T: Scalar> Factors<T> {
    /// Solves in place for the `k > 0` right-hand sides in the columns of `y`, whose rows are in pivot order.
    fn substitute(&self, y: &mut [T], k: usize, trans: Trans) {
        let n = self.l.ptr.len() - 1;
        if trans == Trans::No {
            let mut top = vec![T::ZERO; k];
            for j in 0..n {
                let (i, v) = self.l.column(j);
                top.copy_from_slice(&y[j * k..][..k]);
                subtract(y, &i[1..], &v[1..], &top);
            }
            for j in (0..n).rev() {
                let (i, v) = self.u.column(j);
                let last = i.len() - 1;
                for (y, t) in y[j * k..][..k].iter_mut().zip(&mut top) {
                    *y = y.div(v[last]);
                    *t = *y;
                }
                subtract(y, &i[..last], &v[..last], &top);
            }
            return;
        }
        let of = |v: T| if trans == Trans::Adjoint { v.conj() } else { v };
        // The columns of L and U are the rows of their transposes.
        let dot = |y: &[T], i: &[u32], v: &[T], at: usize, c: usize| {
            i.iter().zip(v).fold(y[at * k + c], |s, (&i, &v)| {
                s.sub(of(v).mul(y[i as usize * k + c]))
            })
        };
        for j in 0..n {
            let (i, v) = self.u.column(j);
            let last = i.len() - 1;
            for c in 0..k {
                y[j * k + c] = dot(y, &i[..last], &v[..last], j, c).div(of(v[last]));
            }
        }
        for j in (0..n).rev() {
            let (i, v) = self.l.column(j);
            for c in 0..k {
                y[j * k + c] = dot(y, &i[1..], &v[1..], j, c);
            }
        }
    }

    /// Solves for `b`, whose row `i` goes to row `from[i]`; row `i` of the result comes from row `to[i]`.
    fn solve(&self, b: &Array, from: &[usize], to: &[usize], trans: Trans) -> Result<Array> {
        let shape = b.shape();
        let k = shape.get(1).copied().unwrap_or(1);
        let b = elements::<T>(b)?;
        let mut y = vec![T::ZERO; b.len()];
        if k > 0 {
            for (i, &p) in from.iter().enumerate() {
                y[p * k..][..k].copy_from_slice(&b[i * k..][..k]);
            }
            self.substitute(&mut y, k, trans);
        }
        let mut x = Vec::with_capacity(y.len());
        for &i in to {
            x.extend_from_slice(&y[i * k..][..k]);
        }
        Array::from_vec(x, shape)
    }
}

/// The order of the columns of the matrix whose columns are the rows of `columns`, which is in canonical format and has
/// the indices `(ptr, row)`.
fn column_order(
    columns: &Compressed,
    ptr: &[usize],
    row: &[usize],
    order: ColumnOrder,
) -> Result<Vec<usize>> {
    let n = ptr.len() - 1;
    let mut q: Vec<usize> = (0..n).collect();
    if order == ColumnOrder::Natural || n == 0 {
        return Ok(q);
    }
    let pattern = SymbolicSparseColMatRef::new_checked(n, n, ptr, None, row);
    let mut inverse = vec![0; n];
    match order {
        ColumnOrder::Colamd => {
            // A row or column is dense above 10 sqrt(n) entries, as in COLAMD; faer's knobs are multiples of n.
            let dense = 10.0 / (n as f64).sqrt();
            let control = colamd::Control {
                dense_row: dense,
                dense_col: dense,
                aggressive: true,
            };
            let mut memory = MemBuffer::new(colamd::order_scratch::<usize>(n, n, row.len()));
            let stack = MemStack::new(&mut memory);
            colamd::order(&mut q, &mut inverse, pattern, control, stack).map_err(out_of_memory)?;
        }
        ColumnOrder::MmdAtPlusA => minimum_degree(&mut q, &mut inverse, pattern)?,
        ColumnOrder::MmdAtA => {
            // Booleans, so that no entry of the product cancels.
            let ones = |m: &Compressed| {
                let nnz = m.data().shape()[0];
                let ones = Array::from_vec(vec![RawBool(1); nnz], &[nnz])?;
                Compressed::new(n, n, m.indptr(), m.indices(), &ones)
            };
            let product = ones(columns)?
                .matmul(&ones(&columns.transposed()?)?)?
                .sort_indices()?;
            let (ptr, row) = (wide(product.indptr())?, wide(product.indices())?);
            let pattern = SymbolicSparseColMatRef::new_checked(n, n, &ptr, None, &row[..ptr[n]]);
            minimum_degree(&mut q, &mut inverse, pattern)?;
        }
        ColumnOrder::Natural => unreachable!("returned above"),
    }
    Ok(q)
}

fn out_of_memory<E>(_: E) -> Error {
    Error::Runtime("out of memory in the column ordering".into())
}

/// AMD on the pattern of `A^T + A`.
fn minimum_degree(
    q: &mut [usize],
    inverse: &mut [usize],
    pattern: SymbolicSparseColMatRef<'_, usize>,
) -> Result<()> {
    let nnz = pattern.compute_nnz();
    let mut memory = MemBuffer::new(amd::order_scratch::<usize>(q.len(), nnz));
    let stack = MemStack::new(&mut memory);
    amd::order(q, inverse, pattern, amd::Control::default(), stack).map_err(out_of_memory)?;
    Ok(())
}

/// Checked indices as positions.
fn wide(a: &Array) -> Result<Vec<usize>> {
    Ok(elements::<i64>(a)?.iter().map(|&i| i as usize).collect())
}

enum Typed {
    F32(Factors<f32>),
    F64(Factors<f64>),
    C64(Factors<Complex<f32>>),
    C128(Factors<Complex<f64>>),
}

/// Binds the factors of whichever type `$lu` holds to `$f`.
macro_rules! with_factors {
    ($lu:expr, $f:ident => $body:expr) => {
        match $lu {
            Typed::F32($f) => $body,
            Typed::F64($f) => $body,
            Typed::C64($f) => $body,
            Typed::C128($f) => $body,
        }
    };
}

/// The factorization `Pr A Pc = L U` of a square sparse matrix, with `L` unit lower and `U` upper triangular: what
/// SciPy's `splu` and `spilu` return.
pub struct SparseLu {
    perm_r: Vec<usize>,
    perm_c: Vec<usize>,
    dtype: DType,
    factors: Typed,
}

impl SparseLu {
    /// Factorizes `a`, whose values are computed with as `float32`, `float64` or complex numbers. An exactly singular
    /// matrix is an [`Error::Runtime`].
    pub fn new(a: &Compressed, options: &LuOptions) -> Result<SparseLu> {
        Self::of_transpose(&a.transposed()?, options)
    }

    /// Factorizes the transpose of `a`: its arrays are those of the factorized matrix in compressed sparse columns.
    pub fn of_transpose(a: &Compressed, options: &LuOptions) -> Result<SparseLu> {
        let (n, m) = a.shape();
        if n != m || a.block() != (1, 1) {
            return Err(Error::Value("can only factor square matrices".into()));
        }
        if n > u32::MAX as usize {
            return Err(Error::Value("the matrix is too large to factor".into()));
        }
        let summed;
        let a = if a.has_canonical_format()? {
            a
        } else {
            summed = a.sum_duplicates()?;
            &summed
        };
        let dtype = float_dtype(&[a.data()])?;
        let (ptr, mut row) = (wide(a.indptr())?, wide(a.indices())?);
        row.truncate(ptr[n]);
        let q = column_order(a, &ptr, &row, options.column_order)?;
        let (factors, perm_r) = with_float!(dtype, T => {
            let val = elements::<T>(a.data())?;
            let (factors, pivot) = factorize::<T>(&ptr, &row, &val, &q, options)?;
            (<T as Scalar>::wrap(factors), pivot)
        });
        let mut perm_c = vec![0; n];
        for (j, &col) in q.iter().enumerate() {
            perm_c[col] = j;
        }
        Ok(SparseLu {
            perm_r,
            perm_c,
            dtype,
            factors,
        })
    }

    /// The number of rows, and of columns.
    pub fn len(&self) -> usize {
        self.perm_r.len()
    }

    pub fn is_empty(&self) -> bool {
        self.perm_r.is_empty()
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// The stored entries of `L` and `U`, with both diagonals.
    pub fn nnz(&self) -> usize {
        with_factors!(&self.factors, f => f.l.idx.len() + f.u.idx.len())
    }

    /// Row `i` of `A` is row `perm_r[i]` of `L U`; `int32`.
    pub fn perm_r(&self) -> Result<Array> {
        array(self.perm_r.iter().map(|&i| i as i32).collect())
    }

    /// Column `j` of `A` is column `perm_c[j]` of `L U`; `int32`.
    pub fn perm_c(&self) -> Result<Array> {
        array(self.perm_c.iter().map(|&i| i as i32).collect())
    }

    /// `L^T` by rows: its arrays are those of `L` in compressed sparse columns.
    pub fn l_transposed(&self) -> Result<Compressed> {
        with_factors!(&self.factors, f => f.l.export(self.len()))
    }

    /// `U^T` by rows: its arrays are those of `U` in compressed sparse columns.
    pub fn u_transposed(&self) -> Result<Compressed> {
        with_factors!(&self.factors, f => f.u.export(self.len()))
    }

    /// Solves `A x = b`, `A^T x = b` or `A^H x = b` for a vector `b` or for every column of a matrix, in the dtype of
    /// the factors.
    pub fn solve(&self, b: &Array, trans: Trans) -> Result<Array> {
        let shape = b.shape();
        if !(1..=2).contains(&shape.len()) || shape[0] != self.len() {
            return Err(Error::Value("b is of incompatible size".into()));
        }
        let complex = |d: DType| matches!(d, DType::C64 | DType::C128);
        if complex(b.dtype()) && !complex(self.dtype) {
            return Err(Error::Type(
                "cannot solve a complex right-hand side with real factors".into(),
            ));
        }
        let (from, to) = match trans {
            Trans::No => (&self.perm_r, &self.perm_c),
            _ => (&self.perm_c, &self.perm_r),
        };
        with_factors!(&self.factors, f => f.solve(b, from, to, trans))
    }
}

/// Solves a triangular system for a vector `b` or for every column of a matrix: SciPy's `spsolve_triangular`.
///
/// The matrix of the system is `a`, or `a^T` if `transpose`, and `lower` says which triangle of *that* matrix it is;
/// entries in the other triangle are not read. With `unit_diagonal` the diagonal is taken to be ones. A zero on the
/// diagonal is an [`Error::LinAlg`].
pub fn solve_triangular(
    a: &Compressed,
    b: &Array,
    transpose: bool,
    lower: bool,
    unit_diagonal: bool,
) -> Result<Array> {
    let (n, m) = a.shape();
    if n != m || a.block() != (1, 1) {
        return Err(Error::Value("A must be a square matrix".into()));
    }
    let shape = b.shape();
    if !(1..=2).contains(&shape.len()) || shape[0] != n {
        return Err(Error::Value("dimension mismatch".into()));
    }
    let k = shape.get(1).copied().unwrap_or(1);
    let (ptr, col) = (wide(a.indptr())?, wide(a.indices())?);
    with_float!(float_dtype(&[a.data(), b])?, T => {
        let val = elements::<T>(a.data())?;
        let mut diag = vec![T::ONE; n];
        if !unit_diagonal {
            for (i, d) in diag.iter_mut().enumerate() {
                *d = (ptr[i]..ptr[i + 1])
                    .filter(|&p| col[p] == i)
                    .fold(T::ZERO, |s, p| s.add(val[p]));
                if !d.nonzero() {
                    return Err(Error::LinAlg("A is singular: zero entry on diagonal.".into()));
                }
            }
        }
        let mut x = elements::<T>(b)?.into_owned();
        for step in 0..n {
            let i = if lower { step } else { n - 1 - step };
            // Row i of `a` is row i of the matrix of the system, or its column i if transposed.
            if transpose {
                for x in &mut x[i * k..][..k] {
                    *x = x.div(diag[i]);
                }
            }
            for p in ptr[i]..ptr[i + 1] {
                let j = col[p];
                // Rows that are done are read from, and rows to come are written to.
                if j == i || (j < i) != (lower != transpose) {
                    continue;
                }
                let (to, from) = if transpose { (j, i) } else { (i, j) };
                for c in 0..k {
                    x[to * k + c] = x[to * k + c].sub(val[p].mul(x[from * k + c]));
                }
            }
            if !transpose {
                for x in &mut x[i * k..][..k] {
                    *x = x.div(diag[i]);
                }
            }
        }
        Array::from_vec(x, shape)
    })
}
