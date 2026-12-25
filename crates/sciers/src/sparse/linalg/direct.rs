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

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::sparse::SymbolicSparseColMatRef;
use faer::sparse::linalg::{amd, colamd};
use faer::traits::ComplexField;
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

/// The most columns of a supernode, so that its dense block stays in the cache.
const WIDTH: usize = 128;

/// Adjacent columns `first..=last` of `L` with one structure below them, stored in one order of rows: column `c` has
/// the rows of column `first` from position `c - first` on, the first of which is its pivot row. So they form a dense
/// block. Each column of an incomplete factorization is a supernode of its own.
struct Supernode {
    first: usize,
    last: usize,
    /// The part of the structure that searches still need, once pruned.
    pruned: Option<(usize, usize)>,
    /// The last column whose search reached this, and the first column of this that it reached.
    seen: usize,
    from: usize,
}

/// The rows that column `j` of the factors can have, by a depth-first search from the rows of `A` through the graph of
/// the supernodes of `L`.
#[derive(Default)]
struct Search {
    /// The supernodes reached, each after all that it updates.
    order: Vec<usize>,
    /// The rows reached that are no pivots yet, and for each row the last column whose search did.
    lower: Vec<usize>,
    seen: Vec<usize>,
    stack: Vec<(usize, usize)>,
}

impl Search {
    /// For the incomplete factorization: notes that `row` has an entry, and if it is a pivot's, that its column of `L`
    /// is to be applied.
    fn touch(
        &mut self,
        row: usize,
        j: usize,
        pivot: &[usize],
        next: &mut BinaryHeap<Reverse<usize>>,
    ) {
        if self.seen[row] != j {
            self.seen[row] = j;
            match pivot[row] {
                NONE => self.lower.push(row),
                k => next.push(Reverse(k)),
            }
        }
    }

    /// Notes `row`, and says which supernode to enter for it, if a new one.
    fn visit(
        &mut self,
        row: usize,
        j: usize,
        pivot: &[usize],
        nodes: &mut [Supernode],
        sup: &[usize],
    ) -> Option<usize> {
        let k = pivot[row];
        if k == NONE {
            if self.seen[row] != j {
                self.seen[row] = j;
                self.lower.push(row);
            }
            return None;
        }
        let node = &mut nodes[sup[k]];
        if node.seen == j {
            node.from = node.from.min(k);
            return None;
        }
        (node.seen, node.from) = (j, k);
        Some(sup[k])
    }
}

/// For the block of the `t.len()` columns of a supernode from `first` on: solves its triangle for `t`, and adds to
/// `below` what the columns under it times `t` give.
#[inline(always)]
fn block<T: Scalar>(l: &Factor<T>, first: usize, t: &mut [T], below: &mut [T]) {
    let (w, m) = (t.len(), below.len());
    for a in 0..w {
        let column = l.column(first + a).1;
        let top = t[a];
        for (t, &v) in t[a + 1..].iter_mut().zip(&column[1..w - a]) {
            *t = t.sub(v.mul(top));
        }
    }
    let tail = |a: usize| &l.column(first + a).1[w - a..][..m];
    let mut a = 0;
    while a + 4 <= w {
        let (c0, c1, c2, c3) = (tail(a), tail(a + 1), tail(a + 2), tail(a + 3));
        let (t0, t1, t2, t3) = (t[a], t[a + 1], t[a + 2], t[a + 3]);
        for ((((y, &v0), &v1), &v2), &v3) in below.iter_mut().zip(c0).zip(c1).zip(c2).zip(c3) {
            *y = y.add(v0.mul(t0).add(v1.mul(t1)).add(v2.mul(t2).add(v3.mul(t3))));
        }
        a += 4;
    }
    for (a, &top) in t.iter().enumerate().skip(a) {
        for (y, &v) in below.iter_mut().zip(tail(a)) {
            *y = y.add(v.mul(top));
        }
    }
}

/// `x -= L t` for the columns `first..first + w` of a supernode, after solving its triangle for `t`, which `x` holds in
/// their pivot rows.
fn update<T: Scalar>(
    l: &Factor<T>,
    first: usize,
    w: usize,
    x: &mut [T],
    t: &mut Vec<T>,
    below: &mut Vec<T>,
) {
    let (rows, values) = l.column(first);
    if w == 1 {
        let top = x[rows[0] as usize];
        if top.nonzero() {
            subtract(x, &rows[1..], &values[1..], &[top]);
        }
        return;
    }
    let (mut top, mut out) = (std::mem::take(t), std::mem::take(below));
    top.clear();
    top.extend(rows[..w].iter().map(|&r| x[r as usize]));
    out.clear();
    out.resize(rows.len() - w, T::ZERO);
    // Where the machine has wider vectors than the ones built for, this is built for those too and picked at run time.
    // The closure gives its vectors back, so that it is only `FnOnce`: else what is called is a shim around it, which
    // is not inlined, and the code stays narrow.
    (*t, *below) = <f64 as ComplexField>::Arch::default().dispatch(
        #[inline(always)]
        move || {
            block(l, first, &mut top, &mut out);
            (top, out)
        },
    );
    for (&r, &y) in rows[w..].iter().zip(below.iter()) {
        x[r as usize] = x[r as usize].sub(y);
    }
    for (&r, &top) in rows[..w].iter().zip(t.iter()) {
        x[r as usize] = top;
    }
}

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
    let mut nodes = Vec::<Supernode>::new();
    let mut sup = Vec::<usize>::with_capacity(n);
    let mut pruned = Vec::<u32>::new();
    let mut search = Search {
        seen: vec![NONE; n],
        ..Search::default()
    };
    let (mut t, mut below, mut upper) = (Vec::new(), Vec::new(), Vec::new());
    // The candidates of an incomplete column: how large, whether of `U`, row or its column, value.
    let mut kept = Vec::<(f64, bool, usize, T)>::new();
    let mut entries = 0usize;
    // The columns of L that the incomplete column has yet to be updated with.
    let mut next = BinaryHeap::new();

    for j in 0..n {
        let col = q[j];
        let a = ptr[col]..ptr[col + 1];

        search.order.clear();
        search.lower.clear();
        upper.clear();
        // The largest entry of the column, which dropping is relative to.
        let scale = val[a.clone()].iter().fold(0.0_f64, |m, v| m.max(v.size()));
        if let Some(drop) = options.drop {
            // As in ILUT, an entry of U is dropped before it updates anything. So the columns are taken one by one, in
            // their order, which is a topological one.
            for p in a.clone() {
                x[row[p]] = x[row[p]].add(val[p]);
                search.touch(row[p], j, &pivot, &mut next);
            }
            while let Some(Reverse(k)) = next.pop() {
                let top = l.idx[l.ptr[k]] as usize;
                let value = x[top];
                if !value.nonzero() || value.size() < drop.tol * scale {
                    x[top] = T::ZERO;
                    continue;
                }
                upper.push((top, k));
                let (rows, values) = l.column(k);
                for (&r, &v) in rows[1..].iter().zip(&values[1..]) {
                    let r = r as usize;
                    x[r] = x[r].sub(v.mul(value));
                    search.touch(r, j, &pivot, &mut next);
                }
            }
        } else {
            for &r in &row[a.clone()] {
                let Some(node) = search.visit(r, j, &pivot, &mut nodes, &sup) else {
                    continue;
                };
                search.stack.push((node, 0));
                'search: while let Some(&(s, mut next)) = search.stack.last() {
                    // What the last column of a supernode reaches, all of it does.
                    let below = match nodes[s].pruned {
                        Some((start, stop)) => &pruned[start..stop],
                        None => &l.column(nodes[s].last).0[1..],
                    };
                    while next < below.len() {
                        let child = below[next] as usize;
                        next += 1;
                        if let Some(node) = search.visit(child, j, &pivot, &mut nodes, &sup) {
                            search.stack.last_mut().expect("not empty").1 = next;
                            search.stack.push((node, 0));
                            continue 'search;
                        }
                    }
                    search.order.push(s);
                    search.stack.pop();
                }
            }

            // x = L \ A[:, col], in the topological order that the search found backwards.
            for p in a.clone() {
                x[row[p]] = x[row[p]].add(val[p]);
            }
            for &s in search.order.iter().rev() {
                let Supernode { from, last, .. } = nodes[s];
                update(&l, from, last + 1 - from, &mut x, &mut t, &mut below);
                // The entries of U: the row of x where each is, and its column.
                upper.extend((from..=last).map(|k| (l.idx[l.ptr[k]] as usize, k)));
            }
        }

        // The pivot: the diagonal if it is large enough, else the largest.
        let (mut at, mut largest) = (NONE, 0.0);
        for &i in &search.lower {
            if x[i].size() > largest {
                (at, largest) = (i, x[i].size());
            }
        }
        if at == NONE {
            return Err(Error::Runtime("Factor is exactly singular".into()));
        }
        if pivot[col] == NONE && search.seen[col] == j {
            let size = x[col].size();
            if size != 0.0 && size >= options.diag_pivot_thresh * largest {
                at = col;
            }
        }
        let diag = x[at];
        // Whether this column goes on the supernode of the one before: it was reached, so this column has all of its
        // rows below, and if it has no more, the two have one structure.
        let mut joins = false;
        match options.drop {
            None => {
                for &(i, k) in &upper {
                    u.push(k, x[i]);
                }
                u.push(j, diag);
                if j > 0 {
                    let node = &nodes[sup[j - 1]];
                    joins = node.seen == j
                        && j - node.first < WIDTH
                        && search.lower.len() == l.ptr[j] - l.ptr[j - 1] - 1;
                }
                if joins {
                    // The pivot row goes first of those below, in every column of the block.
                    let below = l.ptr[j - 1] + 1;
                    let p = l.idx[below..l.ptr[j]]
                        .iter()
                        .position(|&r| r as usize == at)
                        .expect("the same rows");
                    for c in nodes[sup[j - 1]].first..j {
                        let here = l.ptr[c] + j - c;
                        l.idx.swap(here, here + p);
                        l.val.swap(here, here + p);
                    }
                    for q in below..l.ptr[j] {
                        let r = l.idx[q] as usize;
                        let v = if q == below { T::ONE } else { x[r].div(diag) };
                        l.push(r, v);
                    }
                } else {
                    l.push(at, T::ONE);
                    for &i in &search.lower {
                        if i != at {
                            l.push(i, x[i].div(diag));
                        }
                    }
                }
            }
            Some(drop) => {
                let scale = val[a.clone()].iter().fold(0.0_f64, |m, v| m.max(v.size()));
                kept.clear();
                for &(i, k) in &upper {
                    let size = x[i].size() / scale;
                    if size >= drop.tol && x[i].nonzero() {
                        kept.push((size, true, k, x[i]));
                    }
                }
                for &i in &search.lower {
                    let v = x[i].div(diag);
                    if i != at && v.size() >= drop.tol && v.nonzero() {
                        kept.push((v.size(), false, i, v));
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
                for &(_, upper, k, v) in &kept {
                    if upper {
                        u.push(k, v);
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
        pivot[at] = j;
        for &(i, _) in &upper {
            x[i] = T::ZERO;
        }
        for &i in &search.lower {
            x[i] = T::ZERO;
        }
        // Supernodes, and the pruning below, are for the search of the complete factorization.
        if options.drop.is_some() {
            continue;
        }
        if joins {
            let s = sup[j - 1];
            nodes[s].last = j;
            sup.push(s);
        } else {
            sup.push(nodes.len());
            nodes.push(Supernode {
                first: j,
                last: j,
                pruned: None,
                seen: NONE,
                from: j,
            });
        }

        // Symmetric pruning: where a supernode updates this column and has its pivot row below, a search through it
        // need only go to the rows that are pivots by now, as it reaches the others through this column.
        for &s in &search.order {
            let below = &l.column(nodes[s].last).0[1..];
            if s == sup[j] || nodes[s].pruned.is_some() || !below.contains(&(at as u32)) {
                continue;
            }
            let start = pruned.len();
            pruned.extend(below.iter().filter(|&&r| pivot[r as usize] != NONE));
            nodes[s].pruned = Some((start, pruned.len()));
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

    /// [`substitute`](Self::substitute) of `A y = y` for a vector that may be mostly zeros, which
    /// pass over their columns.
    fn substitute_sparse(&self, y: &mut [T]) {
        let n = self.l.ptr.len() - 1;
        for j in 0..n {
            let t = y[j];
            if t.nonzero() {
                let (i, v) = self.l.column(j);
                for (&i, &v) in i[1..].iter().zip(&v[1..]) {
                    y[i as usize] = y[i as usize].sub(v.mul(t));
                }
            }
        }
        for j in (0..n).rev() {
            if y[j].nonzero() {
                let (i, v) = self.u.column(j);
                let last = i.len() - 1;
                let t = y[j].div(v[last]);
                y[j] = t;
                for (&i, &v) in i[..last].iter().zip(&v[..last]) {
                    y[i as usize] = y[i as usize].sub(v.mul(t));
                }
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
        ColumnOrder::Colamd => q = colamd_order(ptr, row)?,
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

    /// The factorization of a basis of the simplex method, given by columns without stored zeros.
    /// Most of such a matrix can be permuted to triangular form, which fills in nothing: columns
    /// with one entry come first, then rows with one, and only what is left is ordered by COLAMD.
    pub(crate) fn of_basis(ptr: &[usize], row: &[usize], val: &[f64]) -> Result<SparseLu> {
        let n = ptr.len() - 1;
        let (order, preferred) = triangular_order(ptr, row)?;
        // The rows are renumbered so that the pivot that is wanted is on the diagonal.
        let mut label = vec![0; n];
        for (j, &i) in preferred.iter().enumerate() {
            label[i] = j;
        }
        let row: Vec<usize> = row.iter().map(|&i| label[i]).collect();
        let options = LuOptions {
            diag_pivot_thresh: 0.1,
            ..LuOptions::default()
        };
        let (factors, pivot) = factorize::<f64>(ptr, &row, val, &order, &options)?;
        let mut perm_c = vec![0; n];
        for (j, &col) in order.iter().enumerate() {
            perm_c[col] = j;
        }
        Ok(SparseLu {
            perm_r: label.iter().map(|&i| pivot[i]).collect(),
            perm_c,
            dtype: DType::F64,
            factors: <f64 as Scalar>::wrap(factors),
        })
    }

    /// [`solve`](Self::solve) in place for one right-hand side of `float64` factors, without the way
    /// through arrays: for the simplex method, which solves very often. `work` is scratch.
    pub(crate) fn solve_in_place(&self, b: &mut [f64], work: &mut Vec<f64>, trans: Trans) {
        let (from, to) = match trans {
            Trans::No => (&self.perm_r, &self.perm_c),
            _ => (&self.perm_c, &self.perm_r),
        };
        work.resize(b.len(), 0.0);
        for (&b, &p) in b.iter().zip(from) {
            work[p] = b;
        }
        let Typed::F64(factors) = &self.factors else {
            unreachable!("only of float64 matrices");
        };
        if trans == Trans::No {
            factors.substitute_sparse(work);
        } else {
            factors.substitute(work, 1, trans);
        }
        for (b, &i) in b.iter_mut().zip(to) {
            *b = work[i];
        }
    }
}

/// The order of the columns for [`SparseLu::of_basis`], and for each column the row that its
/// pivot should be in.
fn triangular_order(ptr: &[usize], row: &[usize]) -> Result<(Vec<usize>, Vec<usize>)> {
    let n = ptr.len() - 1;
    // The columns of each row.
    let mut row_ptr = vec![0; n + 1];
    for &i in row {
        row_ptr[i + 1] += 1;
    }
    for i in 0..n {
        row_ptr[i + 1] += row_ptr[i];
    }
    let mut next = row_ptr.clone();
    let mut col = vec![0; row.len()];
    for j in 0..n {
        for &i in &row[ptr[j]..ptr[j + 1]] {
            col[next[i]] = j;
            next[i] += 1;
        }
    }
    let mut preferred = vec![NONE; n];
    let mut row_left = vec![true; n];
    let mut order = Vec::with_capacity(n);
    // Columns with one entry among the rows that are left, and then rows with one column.
    let peel = |of: &[usize],
                at: &[usize],
                other_of: &[usize],
                other: &[usize],
                by_column: bool,
                preferred: &mut [usize],
                row_left: &mut [bool],
                order: &mut Vec<usize>| {
        let left = |line: usize, row_left: &[bool], preferred: &[usize]| {
            if by_column {
                row_left[line]
            } else {
                preferred[line] == NONE
            }
        };
        let mut count: Vec<usize> = (0..n)
            .map(|k| {
                at[of[k]..of[k + 1]]
                    .iter()
                    .filter(|&&l| left(l, row_left, preferred))
                    .count()
            })
            .collect();
        let mut single: Vec<usize> = (0..n)
            .rev()
            .filter(|&k| {
                let done = if by_column {
                    preferred[k] != NONE
                } else {
                    !row_left[k]
                };
                !done && count[k] == 1
            })
            .collect();
        while let Some(k) = single.pop() {
            let Some(&l) = at[of[k]..of[k + 1]]
                .iter()
                .find(|&&l| left(l, row_left, preferred))
            else {
                continue;
            };
            let (i, j) = if by_column { (l, k) } else { (k, l) };
            preferred[j] = i;
            row_left[i] = false;
            order.push(j);
            for &k in &other[other_of[l]..other_of[l + 1]] {
                count[k] = count[k].saturating_sub(1);
                let done = if by_column {
                    preferred[k] != NONE
                } else {
                    !row_left[k]
                };
                if !done && count[k] == 1 {
                    single.push(k);
                }
            }
        }
    };
    peel(
        ptr,
        row,
        &row_ptr,
        &col,
        true,
        &mut preferred,
        &mut row_left,
        &mut order,
    );
    peel(
        &row_ptr,
        &col,
        ptr,
        row,
        false,
        &mut preferred,
        &mut row_left,
        &mut order,
    );

    // What is left, with its own numbers.
    let rows: Vec<usize> = (0..n).filter(|&i| row_left[i]).collect();
    let columns: Vec<usize> = (0..n).filter(|&j| preferred[j] == NONE).collect();
    let mut place = vec![NONE; n];
    for (k, &i) in rows.iter().enumerate() {
        place[i] = k;
    }
    let mut part_ptr = vec![0];
    let mut part = Vec::new();
    for (&j, &i) in columns.iter().zip(&rows) {
        preferred[j] = i;
        part.extend(
            row[ptr[j]..ptr[j + 1]]
                .iter()
                .filter_map(|&i| Some(place[i]).filter(|&k| k != NONE)),
        );
        part_ptr.push(part.len());
    }
    if !columns.is_empty() {
        let q = colamd_order(&part_ptr, &part)?;
        order.extend(q.into_iter().map(|k| columns[k]));
    }
    Ok((order, preferred))
}

/// The columns of a square pattern in the order of COLAMD.
fn colamd_order(ptr: &[usize], row: &[usize]) -> Result<Vec<usize>> {
    let n = ptr.len() - 1;
    let pattern = SymbolicSparseColMatRef::new_checked(n, n, ptr, None, row);
    let (mut q, mut inverse) = (vec![0; n], vec![0; n]);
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
    Ok(q)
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
