//! `scipy.cluster.hierarchy`: hierarchical clustering.
//!
//! [`linkage`] builds the tree of merges as a linkage matrix, which the other functions read. All
//! of them refuse a matrix whose clusters do not form a tree.

use numers::{Array, Error, Result};

pub use super::leaf_order::optimal_leaf_ordering;
pub use super::linkage::{Method, linkage};
use super::{condensed, reals};

/// A checked linkage matrix of `rows` merges of `rows + 1` points.
pub(super) struct Tree {
    pub z: Vec<f64>,
    pub rows: usize,
}

/// The elements of a matrix with four columns.
fn table(x: &Array, name: &str) -> Result<(Vec<f64>, usize)> {
    match *x.shape() {
        [rows, 4] if rows > 0 => Ok((reals(x)?, rows)),
        _ => Err(Error::Value(format!(
            "{name} must have 4 columns and at least one row."
        ))),
    }
}

/// The first of SciPy's conditions that the rows of a linkage matrix break.
fn defect(z: &[f64]) -> Option<&'static str> {
    let rows = z.len() / 4;
    let n = rows + 1;
    let any = |f: &dyn Fn(usize, &[f64; 4]) -> bool| {
        z.as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .any(|(i, r)| f(i, r))
    };
    if any(&|_, r| r[0] < 0.0 || r[1] < 0.0) {
        Some("contains negative indices.")
    } else if any(&|_, r| r[2] < 0.0) {
        Some("contains negative distances.")
    } else if any(&|_, r| r[3] < 0.0) {
        Some("contains negative counts.")
    } else if any(&|_, r| r[3] > n as f64) {
        Some("contains excessive observations in a cluster")
    } else if any(&|i, r| r[0].max(r[1]) >= (n + i) as f64) {
        Some("uses non-singleton cluster before it is formed.")
    } else {
        let mut used = vec![false; 2 * n];
        any(&|_, r| !(r[0] >= 0.0 && r[1] >= 0.0))
            .then_some("contains negative indices.")
            .or_else(|| {
                z.as_chunks::<4>()
                    .0
                    .iter()
                    .flat_map(|r| [r[0] as usize, r[1] as usize])
                    .any(|c| std::mem::replace(&mut used[c], true))
                    .then_some("uses the same cluster more than once.")
            })
    }
}

/// `scipy.cluster.hierarchy.is_valid_linkage` for the values: what is wrong with them, if anything.
/// Like SciPy, it accepts any values in a matrix of one row.
pub fn linkage_defect(z: &Array) -> Result<Option<&'static str>> {
    let (z, rows) = table(z, "Linkage matrix")?;
    Ok((rows > 1).then(|| defect(&z)).flatten())
}

impl Tree {
    pub fn new(z: &Array) -> Result<Self> {
        let (z, rows) = table(z, "Linkage matrix")?;
        let wrong = match rows {
            // A single row only has to join the two points.
            1 => (!matches!(z[..2], [0.0, 1.0] | [1.0, 0.0]))
                .then_some("of one row must merge the observations 0 and 1."),
            _ => defect(&z),
        };
        match wrong {
            Some(what) => Err(Error::Value(format!("Linkage {what}"))),
            None => Ok(Tree { z, rows }),
        }
    }

    /// The number of points.
    pub fn points(&self) -> usize {
        self.rows + 1
    }

    pub fn children(&self, i: usize) -> [usize; 2] {
        [self.z[4 * i] as usize, self.z[4 * i + 1] as usize]
    }

    pub fn height(&self, i: usize) -> f64 {
        self.z[4 * i + 2]
    }

    /// The rows of the children that are clusters, not points.
    fn internal(&self, i: usize) -> impl DoubleEndedIterator<Item = usize> {
        let n = self.points();
        self.children(i)
            .into_iter()
            .filter_map(move |c| c.checked_sub(n))
    }

    /// The rows below and with `top`, down to `levels` levels, each after its children, the left
    /// ones first.
    fn post_order(&self, top: usize, levels: usize, out: &mut Vec<usize>) {
        out.clear();
        let mut stack = vec![(top, 1)];
        while let Some((i, level)) = stack.pop() {
            out.push(i);
            if level < levels {
                stack.extend(self.internal(i).map(|c| (c, level + 1)));
            }
        }
        out.reverse();
    }

    /// The number of points of every row, where they start in the order of the leaves, and that
    /// order.
    pub fn layout(&self) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
        let n = self.points();
        let mut count = vec![0; self.rows];
        for i in 0..self.rows {
            count[i] = self
                .children(i)
                .iter()
                .map(|&c| c.checked_sub(n).map_or(1, |c| count[c]))
                .sum();
        }
        let mut start = vec![0; self.rows];
        let mut leaves = vec![0; n];
        for i in (0..self.rows).rev() {
            let mut at = start[i];
            for c in self.children(i) {
                match c.checked_sub(n) {
                    Some(c) => {
                        start[c] = at;
                        at += count[c];
                    }
                    None => {
                        leaves[at] = c;
                        at += 1;
                    }
                }
            }
        }
        (count, start, leaves)
    }

    /// The largest of `value` over every cluster and the clusters below it.
    fn largest(&self, value: impl Fn(usize) -> f64) -> Vec<f64> {
        let mut max = Vec::with_capacity(self.rows);
        for i in 0..self.rows {
            let v = self
                .internal(i)
                .fold(value(i), |v, c| if max[c] > v { max[c] } else { v });
            max.push(v);
        }
        max
    }

    /// The flat clusters below the highest nodes whose criterion is at most `cutoff`, numbered
    /// from 1 from left to right.
    fn cut(&self, criterion: &[f64], cutoff: f64) -> Vec<i32> {
        let n = self.points();
        let mut leader = vec![None; self.rows];
        for i in (0..self.rows).rev() {
            if leader[i].is_none() && criterion[i] <= cutoff {
                leader[i] = Some(i);
            }
            for c in self.internal(i) {
                leader[c] = leader[i];
            }
        }
        let mut order = Vec::with_capacity(self.rows);
        self.post_order(self.rows - 1, usize::MAX, &mut order);
        let mut name = vec![0; self.rows];
        let mut out = vec![0; n];
        let mut clusters = 0;
        for i in order {
            for c in self.children(i).into_iter().filter(|&c| c < n) {
                let mut new = || {
                    clusters += 1;
                    clusters
                };
                out[c] = match leader[i] {
                    Some(l) => {
                        if name[l] == 0 {
                            name[l] = new();
                        }
                        name[l]
                    }
                    None => new(),
                };
            }
        }
        out
    }

    /// At most `max` flat clusters, from the lowest cutoff of a monotonic criterion that does it.
    fn cut_into(&self, criterion: &[f64], max: f64) -> Result<Vec<i32>> {
        let n = self.points();
        if max.is_nan() || max < 1.0 {
            return Err(Error::Value("t must be at least 1".into()));
        }
        let max = max as usize;
        if max >= n {
            return Ok((1..=n as i32).collect());
        }
        // SciPy's probes: they matter if the values do not rise with the rows. `above` is one past
        // the last cutoff known to give too many clusters.
        let (mut above, mut high) = (0, n - 1);
        while high > above {
            let mid = (above + high - 1) / 2;
            let clusters = self.cut(criterion, criterion[mid]).into_iter().max();
            if clusters.is_some_and(|c| c as usize > max) {
                above = mid + 1;
            } else {
                high = mid;
            }
        }
        Ok(self.cut(criterion, criterion[high.min(self.rows - 1)]))
    }
}

/// How [`fcluster`] tells where the flat clusters end.
#[derive(Clone, Copy)]
pub enum Criterion<'a> {
    /// No inconsistency coefficient above `t` in a cluster, from the matrix of [`inconsistent`].
    Inconsistent(&'a Array),
    /// No merge above the height `t` in a cluster.
    Distance,
    /// At most `t` clusters.
    Maxclust,
    /// The clusters of the highest nodes whose value is at most `t`, one value for every merge.
    Monocrit(&'a Array),
    /// At most `t` clusters, from the lowest cutoff of these values that does it.
    MaxclustMonocrit(&'a Array),
}

/// `scipy.cluster.hierarchy.fcluster`: the number, from 1, of the flat cluster of every point, as
/// `int32`.
pub fn fcluster(z: &Array, t: f64, criterion: Criterion) -> Result<Array> {
    let tree = Tree::new(z)?;
    let monocrit = |x: &Array| match x.shape() == [tree.rows] {
        true => reals(x),
        false => Err(Error::Value(
            "monocrit must have one value for every row of Z".into(),
        )),
    };
    let out = match criterion {
        Criterion::Inconsistent(r) => {
            let r = tree.statistic(r, 3)?;
            tree.cut(&tree.largest(|i| r[i]), t)
        }
        Criterion::Distance => tree.cut(&tree.largest(|i| tree.height(i)), t),
        Criterion::Maxclust => tree.cut_into(&tree.largest(|i| tree.height(i)), t)?,
        Criterion::Monocrit(x) => tree.cut(&monocrit(x)?, t),
        Criterion::MaxclustMonocrit(x) => tree.cut_into(&monocrit(x)?, t)?,
    };
    Array::from_vec(out, &[tree.points()])
}

impl Tree {
    /// One column of an inconsistency matrix of this tree.
    fn statistic(&self, r: &Array, column: usize) -> Result<Vec<f64>> {
        let (r, rows) = table(r, "Inconsistency matrix")?;
        if rows != self.rows || column > 3 {
            return Err(Error::Value(
                "The inconsistency matrix and linkage matrix each have a different number of rows."
                    .into(),
            ));
        }
        Ok(r.as_chunks::<4>().0.iter().map(|r| r[column]).collect())
    }
}

/// `scipy.cluster.hierarchy.inconsistent`: for every merge the mean, standard deviation and number
/// of the heights of the merges `depth` levels down from it, and its inconsistency coefficient.
pub fn inconsistent(z: &Array, depth: usize) -> Result<Array> {
    let tree = Tree::new(z)?;
    let mut out = Vec::with_capacity(4 * tree.rows);
    let mut below = Vec::new();
    for i in 0..tree.rows {
        tree.post_order(i, depth, &mut below);
        let (mut sum, mut squares) = (0.0, 0.0);
        for &j in &below {
            sum += tree.height(j);
            squares += tree.height(j) * tree.height(j);
        }
        let count = below.len() as f64;
        let mean = sum / count;
        let variance = match below.len() {
            1 => (squares - sum * sum) / count,
            _ => (squares - sum * sum / count) / (count - 1.0),
        };
        let (std, coefficient) = match variance > 0.0 {
            true => (variance.sqrt(), (tree.height(i) - mean) / variance.sqrt()),
            false => (0.0, 0.0),
        };
        out.extend([mean, std, count, coefficient]);
    }
    Array::from_vec(out, &[tree.rows, 4])
}

/// The cophenetic distances of `scipy.cluster.hierarchy.cophenet`: for every pair of points, in
/// condensed form, the height of the merge that first joins them.
pub fn cophenet(z: &Array) -> Result<Array> {
    let tree = Tree::new(z)?;
    let n = tree.points();
    let (count, start, leaves) = tree.layout();
    let mut out = vec![0.0; n * (n - 1) / 2];
    for i in 0..tree.rows {
        let [left, _] = tree.children(i);
        let split = start[i] + left.checked_sub(n).map_or(1, |c| count[c]);
        for &a in &leaves[start[i]..split] {
            for &b in &leaves[split..start[i] + count[i]] {
                if a != b {
                    out[condensed(n, a, b)] = tree.height(i);
                }
            }
        }
    }
    let len = out.len();
    Array::from_vec(out, &[len])
}

/// `scipy.cluster.hierarchy.maxdists`: the largest height of every cluster and those below it.
pub fn maxdists(z: &Array) -> Result<Array> {
    let tree = Tree::new(z)?;
    Array::from_vec(tree.largest(|i| tree.height(i)), &[tree.rows])
}

/// `scipy.cluster.hierarchy.maxRstat`: the largest value in a column of the inconsistency matrix
/// `r` over every cluster and those below it. Column 3 gives `maxinconsts`.
pub fn max_rstat(z: &Array, r: &Array, column: usize) -> Result<Array> {
    let tree = Tree::new(z)?;
    let r = tree.statistic(r, column)?;
    Array::from_vec(tree.largest(|i| r[i]), &[tree.rows])
}

/// `scipy.cluster.hierarchy.leaves_list`: the points from left to right, as `int32`.
pub fn leaves_list(z: &Array) -> Result<Array> {
    let tree = Tree::new(z)?;
    let leaves = tree.layout().2.into_iter().map(|i| i as i32).collect();
    Array::from_vec(leaves, &[tree.points()])
}

/// `scipy.cluster.hierarchy.leaders`: for the flat clusters `t` of every point, the node of each
/// that heads it, and the number of its cluster, both `int32`.
pub fn leaders(z: &Array, t: &Array) -> Result<(Array, Array)> {
    let tree = Tree::new(z)?;
    let n = tree.points();
    if t.shape() != [n] || !t.dtype().is_integer() {
        return Err(Error::Value("Mismatch: len(T)!=Z.shape[0] + 1.".into()));
    }
    let t = t
        .astype(numers::DType::I64)?
        .to_vec::<i64>()
        .expect("cast to this dtype");
    let clusters = t.iter().collect::<std::collections::HashSet<_>>().len();
    // The cluster of every node, and -1 above the leaders.
    let mut name = t;
    name.resize(2 * n - 1, -1);
    let (mut nodes, mut names) = (vec![0i32; clusters], vec![0i32; clusters]);
    let mut found = 0;
    let mut add = |node: usize, cluster: i64, at: usize| -> Result<()> {
        if cluster == -1 {
            return Ok(());
        }
        if found >= clusters {
            return Err(Error::Value(format!(
                "T is not a valid assignment vector. Error found when examining linkage node {at} \
                 (< 2n-1)."
            )));
        }
        (nodes[found], names[found]) = (node as i32, cluster as i32);
        found += 1;
        Ok(())
    };
    let mut order = Vec::with_capacity(tree.rows);
    tree.post_order(tree.rows - 1, usize::MAX, &mut order);
    for i in order {
        let [a, b] = tree.children(i);
        if name[a] == name[b] {
            name[n + i] = name[a];
        } else {
            add(a, name[a], n + i)?;
            add(b, name[b], n + i)?;
        }
    }
    let [a, b] = tree.children(tree.rows - 1);
    if name[a] == name[b] {
        add(2 * n - 2, name[a], 2 * n - 2)?;
    }
    Ok((
        Array::from_vec(nodes, &[clusters])?,
        Array::from_vec(names, &[clusters])?,
    ))
}

/// `scipy.cluster.hierarchy.cut_tree`: the clusters of the points after the first `steps[j]`
/// merges, in column `j` of an `int64` matrix. A step of the number of points or more gives zeros.
pub fn cut_tree(z: &Array, steps: &[usize]) -> Result<Array> {
    let tree = Tree::new(z)?;
    let n = tree.points();
    let (count, start, leaves) = tree.layout();
    // The merges by height; of equal ones, the deeper and the more left first.
    let mut merges = vec![tree.rows - 1];
    let mut next = 0;
    while next < merges.len() {
        let i = merges[next];
        merges.extend(tree.internal(i).rev());
        next += 1;
    }
    merges.reverse();
    merges.sort_by(|&a, &b| tree.height(a).total_cmp(&tree.height(b)));

    let cols = steps.len();
    let mut out = vec![0i64; n.checked_mul(cols).ok_or(Error::Overflow)?];
    let mut group: Vec<i64> = (0..n as i64).collect();
    for step in 0..n {
        if step > 0 {
            let members = &leaves[start[merges[step - 1]]..][..count[merges[step - 1]]];
            let of = |f: fn(i64, i64) -> i64, from| members.iter().map(|&i| group[i]).fold(from, f);
            let (low, high) = (of(i64::min, i64::MAX), of(i64::max, i64::MIN));
            for &i in members {
                group[i] = low;
            }
            for g in &mut group {
                *g -= i64::from(*g > high);
            }
        }
        for (j, _) in steps.iter().enumerate().filter(|&(_, &s)| s == step) {
            for i in 0..n {
                out[i * cols + j] = group[i];
            }
        }
    }
    Array::from_vec(out, &[n, cols])
}
