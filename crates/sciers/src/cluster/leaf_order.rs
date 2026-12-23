//! Optimal leaf ordering (Bar-Joseph, Gifford and Jaakkola, 2001). The dynamic program follows
//! `_optimal_leaf_ordering.pyx`; unlike it, the neighbors that give each minimum are traced back,
//! without which the order found is not the best one.

use numers::{Array, Error, Result};

use super::hierarchy::Tree;
use super::{condensed, distances};

/// `scipy.cluster.hierarchy.optimal_leaf_ordering`: `z` with the children of its merges swapped so
/// that the distances between neighboring leaves, from the condensed matrix `y`, add up to the
/// least. It takes `n^2` memory and about `n^3` time.
pub fn optimal_leaf_ordering(z: &Array, y: &Array) -> Result<Array> {
    let tree = Tree::new(z)?;
    let n = tree.points();
    let (d, points) = distances(y)?;
    if points != n {
        return Err(Error::Value(
            "The distance matrix and the linkage matrix are of different numbers of points".into(),
        ));
    }
    let (count, start, leaves) = tree.layout();
    // Everything is in the order of the leaves, in which every cluster is a range.
    let square = n.checked_mul(n).ok_or(Error::Overflow)?;
    let mut dist = vec![0.0; square];
    for a in 0..n {
        for b in 0..n {
            if a != b {
                dist[a * n + b] = d[condensed(n, leaves[a], leaves[b])];
            }
        }
    }
    let mut position = vec![0; n];
    for (at, &leaf) in leaves.iter().enumerate() {
        position[leaf] = at;
    }
    let child = |c: usize| if c < n { position[c] } else { c };
    let range = |c: usize| match c.checked_sub(n) {
        Some(c) => start[c]..start[c] + count[c],
        None => c..c + 1,
    };
    let children = |row: usize| tree.children(row).map(child);
    // The two ways to split a node into the half with its outer leaf and the half with its inner
    // one.
    let halves = |c: usize| match c.checked_sub(n) {
        Some(row) => {
            let [a, b] = children(row);
            vec![(a, b), (b, a)]
        }
        None => vec![(c, c)],
    };

    // The least sum of an ordering of the smallest cluster with `u` at one end and `w` at the
    // other. The sum of one that goes through the neighbors `m` and `k`:
    let mut best = vec![0f32; square];
    let through = |best: &[f32], u: usize, m: usize, k: usize, w: usize| {
        (f64::from(best[u * n + m] + best[w * n + k]) + dist[m * n + k]) as f32
    };
    let sorted = |x: usize, over: std::ops::Range<usize>, best: &[f32], out: &mut Vec<_>| {
        out.clear();
        out.extend(over.map(|i| (best[i * n + x], i)));
        out.sort_by(|a: &(f32, usize), b| a.0.total_cmp(&b.0));
    };
    let (mut inner_left, mut inner_right) = (Vec::new(), Vec::new());
    for row in 0..tree.rows {
        let [left, right] = children(row);
        for &(u_half, m_half) in &halves(left) {
            for &(w_half, k_half) in &halves(right) {
                let mut closest = f32::INFINITY;
                for m in range(m_half) {
                    for k in range(k_half) {
                        closest = closest.min(dist[m * n + k] as f32);
                    }
                }
                for u in range(u_half) {
                    sorted(u, range(m_half), &best, &mut inner_left);
                    for w in range(w_half) {
                        sorted(w, range(k_half), &best, &mut inner_right);
                        let mut min = f32::INFINITY;
                        for &(um, m) in &inner_left {
                            if um + inner_right[0].0 + closest >= min {
                                break;
                            }
                            for &(wk, k) in &inner_right {
                                if um + wk + closest >= min {
                                    break;
                                }
                                min = min.min(through(&best, u, m, k, w));
                            }
                        }
                        (best[u * n + w], best[w * n + u]) = (min, min);
                    }
                }
            }
        }
    }

    // From the root down: the ends of the best ordering of a node give the neighbors in the middle,
    // which are ends of its children.
    let mut ends = vec![(0, 0); tree.rows];
    let [left, right] = children(tree.rows - 1);
    // The first pair is taken even if the sums overflow to infinity.
    let mut min = None;
    for u in range(left) {
        for w in range(right) {
            if min.is_none_or(|min| best[u * n + w] < min) {
                (min, ends[tree.rows - 1]) = (Some(best[u * n + w]), (u, w));
            }
        }
    }
    // The half of `c` on the far side of the leaf `end`.
    let across = |c: usize, end: usize| {
        let parts = halves(c);
        let (_, other) = parts[usize::from(!range(parts[0].0).contains(&end))];
        range(other)
    };
    let mut out = tree.z.clone();
    for row in (0..tree.rows).rev() {
        let (first, last) = ends[row];
        let [mut a, mut b] = children(row);
        if !range(a).contains(&first) {
            (a, b) = (b, a);
            out.swap(4 * row, 4 * row + 1);
        }
        let (mut m, mut k, mut min) = (first, last, None);
        for i in across(a, first) {
            for j in across(b, last) {
                let sum = through(&best, first, i, j, last);
                if min.is_none_or(|min| sum < min) {
                    (m, k, min) = (i, j, Some(sum));
                }
            }
        }
        for (c, its) in [(a, (first, m)), (b, (k, last))] {
            if let Some(c) = c.checked_sub(n) {
                ends[c] = its;
            }
        }
    }
    Array::from_vec(out, &[tree.rows, 4])
}
