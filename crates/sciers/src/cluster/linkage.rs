//! Agglomerative clustering, as `_hierarchy.pyx` does it: a minimum spanning tree for single
//! linkage, the nearest-neighbor chain for the other reducible methods, and Müllner's generic
//! algorithm for `centroid` and `median`.

use numers::{Array, Error, Result};

use super::{condensed, distances};

/// How the distance to a merged cluster follows from those to its two parts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Single,
    Complete,
    Average,
    Centroid,
    Median,
    Ward,
    Weighted,
}

impl Method {
    /// The method of SciPy's name.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "single" => Method::Single,
            "complete" => Method::Complete,
            "average" => Method::Average,
            "centroid" => Method::Centroid,
            "median" => Method::Median,
            "ward" => Method::Ward,
            "weighted" => Method::Weighted,
            _ => return None,
        })
    }

    /// The distance from cluster `i` to the union of `x` and `y`, from the distances between the
    /// three and their sizes.
    fn update(self, xi: f64, yi: f64, xy: f64, nx: usize, ny: usize, ni: usize) -> f64 {
        let (x, y, i) = (nx as f64, ny as f64, ni as f64);
        match self {
            Method::Single => xi.min(yi),
            Method::Complete => xi.max(yi),
            Method::Average => (x * xi + y * yi) / (x + y),
            Method::Centroid => {
                (((x * xi * xi) + (y * yi * yi) - (x * y * xy * xy) / (x + y)) / (x + y)).sqrt()
            }
            Method::Median => (0.5 * (xi * xi + yi * yi) - 0.25 * xy * xy).sqrt(),
            Method::Ward => {
                let t = 1.0 / (x + y + i);
                ((i + x) * t * xi * xi + (i + y) * t * yi * yi - i * t * xy * xy).sqrt()
            }
            Method::Weighted => 0.5 * (xi + yi),
        }
    }
}

/// `scipy.cluster.hierarchy.linkage` of a condensed distance matrix, as `pdist` gives it: the
/// `n - 1` merges of `n` points, each as a row `[x, y, distance, size]`. Cluster `n + i` is the one
/// of row `i`.
///
/// `centroid`, `median` and `ward` are meaningful for Euclidean distances only.
pub fn linkage(y: &Array, method: Method) -> Result<Array> {
    let (d, n) = distances(y)?;
    if n < 2 {
        return Err(Error::Value(
            "The number of observations cannot be determined on an empty distance matrix.".into(),
        ));
    }
    let z = match method {
        Method::Single => sorted(spanning_tree(&d, n), n),
        Method::Centroid | Method::Median => generic(d.into_owned(), n, method)?,
        _ => sorted(chain(d.into_owned(), n, method)?, n),
    };
    Array::from_vec(z.concat(), &[n - 1, 4])
}

type Merge = [f64; 4];

/// Single linkage is the minimum spanning tree (Prim), with the merges between points.
fn spanning_tree(d: &[f64], n: usize) -> Vec<Merge> {
    let mut merged = vec![false; n];
    let mut near = vec![f64::INFINITY; n];
    let (mut x, mut y) = (0, 0);
    (0..n - 1)
        .map(|_| {
            let mut min = f64::INFINITY;
            merged[x] = true;
            for i in 0..n {
                if merged[i] {
                    continue;
                }
                let dist = d[condensed(n, x, i)];
                if dist < near[i] {
                    near[i] = dist;
                }
                if near[i] < min {
                    (y, min) = (i, near[i]);
                }
            }
            let row = [x as f64, y as f64, min, 0.0];
            x = y;
            row
        })
        .collect()
}

/// The merges of mutual nearest neighbors, between the slots of the clusters.
fn chain(mut d: Vec<f64>, n: usize, method: Method) -> Result<Vec<Merge>> {
    let mut size = vec![1usize; n];
    let mut chain: Vec<usize> = Vec::with_capacity(n);
    let mut z = Vec::with_capacity(n - 1);
    for _ in 0..n - 1 {
        if chain.is_empty() {
            chain.extend(size.iter().position(|&s| s > 0));
        }
        let (mut x, mut y, min) = loop {
            let x = chain[chain.len() - 1];
            // The previous element wins a tie, so that the chain cannot go in circles.
            let previous = chain.len().checked_sub(2).map(|i| chain[i]);
            let mut y = previous;
            let mut min = previous.map_or(f64::INFINITY, |y| d[condensed(n, x, y)]);
            for i in 0..n {
                if size[i] > 0 && i != x && d[condensed(n, x, i)] < min {
                    (y, min) = (Some(i), d[condensed(n, x, i)]);
                }
            }
            let y = y.ok_or_else(too_far)?;
            if Some(y) == previous {
                break (x, y, min);
            }
            chain.push(y);
        };
        chain.truncate(chain.len() - 2);
        if x > y {
            (x, y) = (y, x);
        }
        let (nx, ny) = (size[x], size[y]);
        z.push([x as f64, y as f64, min, 0.0]);
        (size[x], size[y]) = (0, nx + ny);
        for (i, &ni) in size.iter().enumerate() {
            if ni == 0 || i == y {
                continue;
            }
            let (xi, yi) = (condensed(n, i, x), condensed(n, i, y));
            d[yi] = method.update(d[xi], d[yi], min, nx, ny, ni);
        }
    }
    Ok(z)
}

fn too_far() -> Error {
    Error::Value(
        "find_min_dist cannot find any neighbors closer than inf away. Check that distances \
         contain no negative/infinite/NaN entries. "
            .into(),
    )
}

/// The merges by distance, with the clusters named as in a linkage matrix and their sizes.
fn sorted(mut z: Vec<Merge>, n: usize) -> Vec<Merge> {
    z.sort_by(|a, b| {
        a[2].partial_cmp(&b[2])
            .unwrap_or_else(|| a[2].is_nan().cmp(&b[2].is_nan()))
    });
    // Union-find: the parent of every cluster is the one it was merged into.
    let mut parent: Vec<usize> = (0..2 * n - 1).collect();
    let mut size = vec![1usize; 2 * n - 1];
    let find = |parent: &mut [usize], mut x: usize| {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    };
    for (i, row) in z.iter_mut().enumerate() {
        let x = find(&mut parent, row[0] as usize);
        let y = find(&mut parent, row[1] as usize);
        let new = n + i;
        (parent[x], parent[y]) = (new, new);
        size[new] = size[x] + size[y];
        (row[0], row[1], row[3]) = (x.min(y) as f64, x.max(y) as f64, size[new] as f64);
    }
    z
}

/// The nearest neighbor of `x` among the slots after it.
fn nearest(n: usize, d: &[f64], size: &[usize], x: usize) -> Result<(usize, f64)> {
    let mut found = None;
    let mut min = f64::INFINITY;
    for i in x + 1..n {
        if size[i] > 0 && d[condensed(n, x, i)] < min {
            (found, min) = (Some(i), d[condensed(n, x, i)]);
        }
    }
    found.map(|y| (y, min)).ok_or_else(too_far)
}

/// Müllner's generic algorithm: a heap of lower bounds of the distance from every cluster to its
/// nearest neighbor.
fn generic(mut d: Vec<f64>, n: usize, method: Method) -> Result<Vec<Merge>> {
    let mut size = vec![1usize; n];
    let mut id: Vec<usize> = (0..n).collect();
    let mut neighbor = Vec::with_capacity(n - 1);
    let mut min = Vec::with_capacity(n - 1);
    for x in 0..n - 1 {
        let (y, dist) = nearest(n, &d, &size, x)?;
        neighbor.push(y);
        min.push(dist);
    }
    let mut heap = Heap::new(min.clone());
    let mut z = Vec::with_capacity(n - 1);
    for k in 0..n - 1 {
        let (mut x, mut y, mut dist) = (0, 0, 0.0);
        // The bounds are exact after at most `n - k` of them are renewed.
        for _ in 0..n - k {
            (x, dist) = heap.min();
            y = neighbor[x];
            if dist == d[condensed(n, x, y)] {
                break;
            }
            (y, dist) = nearest(n, &d, &size, x)?;
            (neighbor[x], min[x]) = (y, dist);
            heap.change(x, dist);
        }
        heap.pop();

        let (a, b) = (id[x], id[y]);
        let (nx, ny) = (size[x], size[y]);
        z.push([a.min(b) as f64, a.max(b) as f64, dist, (nx + ny) as f64]);
        // The new cluster takes the slot of `y`.
        (size[x], size[y], id[y]) = (0, nx + ny, n + k);
        for (i, &ni) in size.iter().enumerate() {
            if ni == 0 || i == y {
                continue;
            }
            let (xi, yi) = (condensed(n, i, x), condensed(n, i, y));
            d[yi] = method.update(d[xi], d[yi], dist, nx, ny, ni);
        }
        for i in 0..x {
            if size[i] > 0 && neighbor[i] == x {
                neighbor[i] = y;
            }
        }
        for i in 0..y {
            if size[i] > 0 && d[condensed(n, i, y)] < min[i] {
                (neighbor[i], min[i]) = (y, d[condensed(n, i, y)]);
                heap.change(i, min[i]);
            }
        }
        if y < n - 1 {
            let (to, dist) = nearest(n, &d, &size, y)?;
            (neighbor[y], min[y]) = (to, dist);
            heap.change(y, dist);
        }
    }
    Ok(z)
}

/// A binary heap of the values of the keys `0..n`, whose values can change. Ties are broken as
/// SciPy's heap breaks them, which decides the order of equal merges.
struct Heap {
    values: Vec<f64>,
    keys: Vec<usize>,
    at: Vec<usize>,
    len: usize,
}

impl Heap {
    fn new(values: Vec<f64>) -> Self {
        let n = values.len();
        let mut heap = Heap {
            values,
            keys: (0..n).collect(),
            at: (0..n).collect(),
            len: n,
        };
        for i in (0..n / 2).rev() {
            heap.down(i);
        }
        heap
    }

    /// The key of the smallest value, and that value.
    fn min(&self) -> (usize, f64) {
        (self.keys[0], self.values[0])
    }

    fn pop(&mut self) {
        self.swap(0, self.len - 1);
        self.len -= 1;
        self.down(0);
    }

    fn change(&mut self, key: usize, value: f64) {
        let i = self.at[key];
        let old = std::mem::replace(&mut self.values[i], value);
        if value < old {
            self.up(i);
        } else {
            self.down(i);
        }
    }

    fn up(&mut self, mut i: usize) {
        while i > 0 && self.values[(i - 1) / 2] > self.values[i] {
            self.swap(i, (i - 1) / 2);
            i = (i - 1) / 2;
        }
    }

    fn down(&mut self, mut i: usize) {
        let mut child = 2 * i + 1;
        while child < self.len {
            if child + 1 < self.len && self.values[child + 1] < self.values[child] {
                child += 1;
            }
            if self.values[i] <= self.values[child] {
                break;
            }
            self.swap(i, child);
            i = child;
            child = 2 * i + 1;
        }
    }

    fn swap(&mut self, i: usize, j: usize) {
        self.values.swap(i, j);
        self.keys.swap(i, j);
        self.at[self.keys[i]] = i;
        self.at[self.keys[j]] = j;
    }
}
