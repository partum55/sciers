//! Searches that walk two trees (or a tree and a point) at once, as `scipy/spatial/ckdtree`.

use numers::{Error, Result};

use super::kdtree::{KdTree, Node, Rect, Search, dispatch};

/// What a split changed, to undo it.
struct Undo {
    which: usize,
    axis: usize,
    mins: f64,
    maxes: f64,
    min: f64,
    max: f64,
}

/// The nearest and farthest distance of two hyperrectangles, kept up to date as they are split.
pub(super) struct Tracker<'a, const P: u8, const B: bool> {
    tree: &'a KdTree,
    pub first: Rect,
    second: Rect,
    pub p: f64,
    pub factor: f64,
    pub bound: f64,
    pub min: f64,
    pub max: f64,
    /// Below it, updating the distances is not accurate enough.
    limit: f64,
    stack: Vec<Undo>,
}

impl<'a, const P: u8, const B: bool> Tracker<'a, P, B> {
    /// `bound` is the distance of the search, not yet raised.
    pub fn new(
        tree: &'a KdTree,
        first: Rect,
        second: Rect,
        search: Search,
        bound: f64,
    ) -> Result<Self> {
        let (min, max) = tree.rects::<P, B>(&first, &second, search.p);
        if max.is_infinite() {
            return Err(Error::Value(
                "Encountering floating point overflow. The value of p too large for this dataset; \
                 For such large p, consider using the special case p=np.inf . "
                    .into(),
            ));
        }
        Ok(Tracker {
            tree,
            first,
            second,
            p: search.p,
            factor: search.factor(),
            bound: search.raise(bound),
            min,
            max,
            limit: max,
            stack: Vec::with_capacity(16),
        })
    }

    /// Cuts the first (`which` 0) or the second rectangle down to a child of `node`.
    fn push(&mut self, which: usize, node: &Node, greater: bool) {
        let axis = node.split_dim.expect("an inner node");
        let rect = if which == 0 {
            &self.first
        } else {
            &self.second
        };
        self.stack.push(Undo {
            which,
            axis,
            mins: rect.mins[axis],
            maxes: rect.maxes[axis],
            min: self.min,
            max: self.max,
        });
        let tree = self.tree;
        let before = tree.part::<P, B>(&self.first, &self.second, axis, self.p);
        let rect = if which == 0 {
            &mut self.first
        } else {
            &mut self.second
        };
        if greater {
            rect.mins[axis] = node.split;
        } else {
            rect.maxes[axis] = node.split;
        }
        let after = tree.part::<P, B>(&self.first, &self.second, axis, self.p);

        let limit = self.limit;
        let small = |(min, max): (f64, f64)| (min != 0.0 && min < limit) || max < limit;
        if self.min < limit || self.max < limit || small(before) || small(after) {
            (self.min, self.max) = tree.rects::<P, B>(&self.first, &self.second, self.p);
        } else {
            self.min += after.0 - before.0;
            self.max += after.1 - before.1;
        }
    }

    pub fn push_lesser(&mut self, which: usize, node: &Node) {
        self.push(which, node, false);
    }

    pub fn push_greater(&mut self, which: usize, node: &Node) {
        self.push(which, node, true);
    }

    pub fn pop(&mut self) {
        let undo = self.stack.pop().expect("as many pops as pushes");
        (self.min, self.max) = (undo.min, undo.max);
        let rect = if undo.which == 0 {
            &mut self.first
        } else {
            &mut self.second
        };
        rect.mins[undo.axis] = undo.mins;
        rect.maxes[undo.axis] = undo.maxes;
    }
}

/// Calls `visit` with the four (or two) pairs of children of two nodes, keeping `t` in step.
/// Of a node and itself, the pair of its children is visited once.
fn descend<const P: u8, const B: bool>(
    trees: [&KdTree; 2],
    at: [usize; 2],
    same_tree: bool,
    t: &mut Tracker<P, B>,
    visit: &mut impl FnMut([usize; 2], &mut Tracker<P, B>),
) {
    let (a, b) = (trees[0].nodes[at[0]], trees[1].nodes[at[1]]);
    let same = same_tree && at[0] == at[1];
    match (a.split_dim.is_some(), b.split_dim.is_some()) {
        (false, false) => unreachable!("leaves have no children"),
        (false, true) => {
            t.push_lesser(1, &b);
            visit([at[0], b.lesser], t);
            t.pop();
            t.push_greater(1, &b);
            visit([at[0], b.greater], t);
            t.pop();
        }
        (true, false) => {
            t.push_lesser(0, &a);
            visit([a.lesser, at[1]], t);
            t.pop();
            t.push_greater(0, &a);
            visit([a.greater, at[1]], t);
            t.pop();
        }
        (true, true) => {
            t.push_lesser(0, &a);
            t.push_lesser(1, &b);
            visit([a.lesser, b.lesser], t);
            t.pop();
            t.push_greater(1, &b);
            visit([a.lesser, b.greater], t);
            t.pop();
            t.pop();
            t.push_greater(0, &a);
            if !same {
                t.push_lesser(1, &b);
                visit([a.greater, b.lesser], t);
                t.pop();
            }
            t.push_greater(1, &b);
            visit([a.greater, b.greater], t);
            t.pop();
            t.pop();
        }
    }
}

/// The pairs of points of two nodes that are within the bound of `t`, or all of them if the
/// nodes are wholly inside it.
struct Within<'a> {
    trees: [&'a KdTree; 2],
    same_tree: bool,
}

impl Within<'_> {
    fn walk<const P: u8, const B: bool>(
        &self,
        at: [usize; 2],
        mut inside: bool,
        t: &mut Tracker<P, B>,
        found: &mut impl FnMut(usize, usize),
    ) {
        if !inside {
            if t.min > t.bound * t.factor {
                return;
            }
            inside = t.max < t.bound / t.factor;
        }
        let [first, second] = self.trees;
        let (a, b) = (first.nodes[at[0]], second.nodes[at[1]]);
        if a.split_dim.is_none() && b.split_dim.is_none() {
            let same = self.same_tree && at[0] == at[1];
            // `query_ball_tree` and `query_pairs` of SciPy round in their own ways here.
            let limit = if self.same_tree {
                t.bound / t.factor
            } else {
                t.bound
            };
            let stop = if self.same_tree { t.bound } else { t.max };
            for i in a.start..a.end {
                let from = if same { i + 1 } else { b.start };
                for j in from..b.end {
                    let (i, j) = (first.indices[i], second.indices[j]);
                    if inside
                        || first.distance::<P, B>(first.point(i), second.point(j), t.p, stop)
                            <= limit
                    {
                        found(i, j);
                    }
                }
            }
        } else {
            descend(self.trees, at, self.same_tree, t, &mut |at, t| {
                self.walk(at, inside, t, found);
            });
        }
    }
}

/// The counts of [`KdTree::count_neighbors`].
struct Counter<'a> {
    trees: [&'a KdTree; 2],
    /// The distances, raised and sorted.
    r: &'a [f64],
    /// The weights of the points and of the nodes of each tree.
    weights: [Option<(&'a [f64], Vec<f64>)>; 2],
    cumulative: bool,
    /// One count per distance, and one for what is beyond them.
    counts: Vec<f64>,
}

impl Counter<'_> {
    fn node_weight(&self, side: usize, at: usize) -> f64 {
        match &self.weights[side] {
            Some((_, nodes)) => nodes[at],
            None => (self.trees[side].nodes[at].end - self.trees[side].nodes[at].start) as f64,
        }
    }

    fn point_weight(&self, side: usize, i: usize) -> f64 {
        self.weights[side].as_ref().map_or(1.0, |(w, _)| w[i])
    }

    /// Counts the pairs of two nodes for the distances `r[start..end]`, which are undecided.
    fn walk<const P: u8, const B: bool>(
        &mut self,
        at: [usize; 2],
        start: usize,
        end: usize,
        t: &mut Tracker<P, B>,
    ) {
        let below = |limit: f64| start + self.r[start..end].partition_point(|&r| r < limit);
        let (from, to) = (below(t.min), below(t.max));
        if self.cumulative {
            if to != end {
                let n = self.node_weight(0, at[0]) * self.node_weight(1, at[1]);
                self.counts[to..end].iter_mut().for_each(|c| *c += n);
            }
        } else if from == to {
            let n = self.node_weight(0, at[0]) * self.node_weight(1, at[1]);
            self.counts[from] += n;
        }
        let (start, end) = (from, to);
        if start == end {
            return;
        }
        let [first, second] = self.trees;
        let (a, b) = (first.nodes[at[0]], second.nodes[at[1]]);
        if a.split_dim.is_none() && b.split_dim.is_none() {
            for i in a.start..a.end {
                let i = first.indices[i];
                for j in b.start..b.end {
                    let j = second.indices[j];
                    let d = first.distance::<P, B>(first.point(i), second.point(j), t.p, t.max);
                    let n = self.point_weight(0, i) * self.point_weight(1, j);
                    if self.cumulative {
                        for k in start..end {
                            if d <= self.r[k] {
                                self.counts[k] += n;
                            }
                        }
                    } else {
                        let k = start + self.r[start..end].partition_point(|&r| r < d);
                        self.counts[k] += n;
                    }
                }
            }
        } else {
            descend(self.trees, at, false, t, &mut |at, t| {
                self.walk(at, start, end, t);
            });
        }
    }
}

/// The pairs within a distance with that distance, for a sparse matrix.
struct Sparse<'a> {
    trees: [&'a KdTree; 2],
    found: Vec<(usize, usize, f64)>,
}

impl Sparse<'_> {
    fn walk<const P: u8, const B: bool>(&mut self, at: [usize; 2], t: &mut Tracker<P, B>) {
        if t.min > t.bound {
            return;
        }
        let [first, second] = self.trees;
        let (a, b) = (first.nodes[at[0]], second.nodes[at[1]]);
        if a.split_dim.is_none() && b.split_dim.is_none() {
            for i in a.start..a.end {
                let i = first.indices[i];
                for j in b.start..b.end {
                    let j = second.indices[j];
                    let d = first.distance::<P, B>(first.point(i), second.point(j), t.p, t.bound);
                    if d <= t.bound {
                        let d = match P {
                            2 => d.sqrt(),
                            1 | 3 => d,
                            _ => d.powf(1.0 / t.p),
                        };
                        self.found.push((i, j, d));
                    }
                }
            }
        } else {
            descend(self.trees, at, false, t, &mut |at, t| self.walk(at, t));
        }
    }
}

impl KdTree {
    fn same_dimension(&self, other: &KdTree, what: &str) -> Result<()> {
        match self.m == other.m {
            true => Ok(()),
            false => Err(Error::Value(format!(
                "Trees passed to {what} have different dimensionality"
            ))),
        }
    }

    /// For every point of this tree, the sorted positions of the points of `other` within
    /// distance `r`.
    pub fn query_ball_tree(
        &self,
        other: &KdTree,
        r: f64,
        search: Search,
    ) -> Result<Vec<Vec<usize>>> {
        self.same_dimension(other, "query_ball_tree")?;
        let mut found = vec![Vec::new(); self.n];
        let walk = Within {
            trees: [self, other],
            same_tree: false,
        };
        dispatch!(self, search, P, B => {
            let mut t = Tracker::<P, B>::new(self, self.rect(), other.rect(), search, r)?;
            walk.walk([0, 0], false, &mut t, &mut |i, j| found[i].push(j));
        });
        found.iter_mut().for_each(|f| f.sort_unstable());
        Ok(found)
    }

    /// The pairs `(i, j)` with `i < j` of points within distance `r` of each other.
    pub fn query_pairs(&self, r: f64, search: Search) -> Result<Vec<(usize, usize)>> {
        let mut found = Vec::new();
        let walk = Within {
            trees: [self, self],
            same_tree: true,
        };
        dispatch!(self, search, P, B => {
            let mut t = Tracker::<P, B>::new(self, self.rect(), self.rect(), search, r)?;
            walk.walk([0, 0], false, &mut t, &mut |i, j| found.push((i.min(j), i.max(j))));
        });
        Ok(found)
    }

    /// The sum of the weights of the points under every node.
    pub fn node_weights(&self, weights: &[f64]) -> Result<Vec<f64>> {
        if weights.len() != self.n {
            return Err(Error::Value(
                "Number of weights differ from the number of data points".into(),
            ));
        }
        let mut sums = vec![0.0; self.nodes.len()];
        // Children come after their parent.
        for (at, node) in self.nodes.iter().enumerate().rev() {
            sums[at] = match node.split_dim {
                Some(_) => sums[node.lesser] + sums[node.greater],
                None => self.indices[node.start..node.end]
                    .iter()
                    .fold(0.0, |s, &i| s + weights[i]),
            };
        }
        Ok(sums)
    }

    /// How many pairs of a point of this tree and one of `other` are within each distance of `r`,
    /// or, if not `cumulative`, above the one before and within it (then `r` must not decrease).
    /// With weights for the points of either tree, their products are summed instead.
    pub fn count_neighbors(
        &self,
        other: &KdTree,
        r: &[f64],
        p: f64,
        weights: [Option<&[f64]>; 2],
        cumulative: bool,
    ) -> Result<Vec<f64>> {
        self.same_dimension(other, "count_neighbors")?;
        if !cumulative && r.windows(2).any(|w| w[0] > w[1]) {
            return Err(Error::Value(
                "r must be non-decreasing for non-cumulative counting.".into(),
            ));
        }
        let search = Search { p, eps: 0.0 };
        // The distances once each, sorted, and where each of `r` is among them.
        let mut order: Vec<usize> = (0..r.len()).collect();
        order.sort_by(|&a, &b| r[a].total_cmp(&r[b]));
        let mut unique: Vec<f64> = Vec::new();
        let mut place = vec![0; r.len()];
        for &i in &order {
            if unique.last().is_none_or(|&last| last != r[i]) {
                unique.push(r[i]);
            }
            place[i] = unique.len() - 1;
        }
        if !p.is_infinite() {
            unique
                .iter_mut()
                .filter(|r| !r.is_infinite())
                .for_each(|r| *r = r.powf(p));
        }
        let with_nodes = |tree: &KdTree, w: Option<_>| -> Result<_> {
            let w: Option<&[f64]> = w;
            w.map(|w| Ok::<_, Error>((w, tree.node_weights(w)?)))
                .transpose()
        };
        let mut counter = Counter {
            trees: [self, other],
            r: &unique,
            weights: [
                with_nodes(self, weights[0])?,
                with_nodes(other, weights[1])?,
            ],
            cumulative,
            counts: vec![0.0; unique.len() + 1],
        };
        dispatch!(self, search, P, B => {
            let mut t = Tracker::<P, B>::new(self, self.rect(), other.rect(), search, 0.0)?;
            counter.walk([0, 0], 0, unique.len(), &mut t);
        });
        // Without accumulation, only the first of equal distances has the count.
        Ok((0..r.len())
            .map(|i| match cumulative || i == 0 || place[i - 1] != place[i] {
                true => counter.counts[place[i]],
                false => 0.0,
            })
            .collect())
    }

    /// The pairs `(i, j, distance)` of a point of this tree and one of `other` within distance
    /// `max_distance`, in the order of the search.
    pub fn sparse_distance_matrix(
        &self,
        other: &KdTree,
        max_distance: f64,
        p: f64,
    ) -> Result<Vec<(usize, usize, f64)>> {
        self.same_dimension(other, "sparse_distance_matrix")?;
        let search = Search { p, eps: 0.0 };
        let mut walk = Sparse {
            trees: [self, other],
            found: Vec::new(),
        };
        dispatch!(self, search, P, B => {
            let mut t = Tracker::<P, B>::new(self, self.rect(), other.rect(), search, max_distance)?;
            walk.walk([0, 0], &mut t);
        });
        Ok(walk.found)
    }
}
