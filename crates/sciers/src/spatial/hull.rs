//! Convex hulls and intersections of halfspaces.

use numers::{Array, Error, Result};

use super::distance::Rows;
use super::polytope::{MAX_WIDTH, Polytope, ldexp, random};

/// The rows of `points` as doubles: at least one, of at least two finite coordinates.
pub(super) fn finite_points(points: &Array, most: usize) -> Result<Rows> {
    let points = Rows::new(points)?;
    if points.rows == 0 {
        return Err(Error::Value("No points given".into()));
    }
    if points.cols < 2 {
        return Err(Error::Value("Need at least 2-D data".into()));
    }
    if points.cols > most {
        return Err(Error::NotImplemented(
            "points of more than 16 dimensions, 15 for a triangulation",
        ));
    }
    if points.rows > i32::MAX as usize {
        return Err(Error::Value("too many points".into()));
    }
    if points.data.iter().any(|x| x.is_nan()) {
        return Err(Error::Value("Points cannot contain NaN".into()));
    }
    if points.data.iter().any(|x| x.is_infinite()) {
        return Err(Error::Runtime("points at infinity have no hull".into()));
    }
    Ok(points)
}

/// Rows for a structure of `dim` dimensions that has points already.
pub(super) fn more_points(points: &Array, dim: usize) -> Result<Rows> {
    if points.ndim() != 2 || points.shape()[1] != dim {
        return Err(Error::Value("invalid size for new points array".into()));
    }
    if points.shape()[0] == 0 {
        return Rows::new(points);
    }
    finite_points(points, MAX_WIDTH)
}

/// Moves every coordinate by at most `size` at random, always in the same way; 0 stands for a size well above rounding.
pub(super) fn joggle(points: &mut [f64], dim: usize, size: f64) {
    let largest = points.iter().fold(0.0_f64, |a, x| a.max(x.abs()));
    let size = if size > 0.0 {
        size
    } else {
        1e5 * dim as f64 * f64::EPSILON * largest
    };
    let mut state = points.len() as u64;
    for x in points {
        *x += size * (random(&mut state) as f64 / u64::MAX as f64 * 2.0 - 1.0);
    }
}

pub(super) fn matrix<T: numers::dtype::Item>(data: Vec<T>, cols: usize) -> Result<Array> {
    let rows = data.len() / cols.max(1);
    Array::from_vec(data, &[rows, cols])
}

/// The unit normal of the facet `f` and its offset.
fn equation(hull: &Polytope, f: usize) -> Vec<f64> {
    let mut n = hull.raw_normal(f);
    let largest = n.iter().fold(0.0_f64, |a, x| a.max(x.abs()));
    let norm = largest * n.iter().map(|x| (x / largest).powi(2)).sum::<f64>().sqrt();
    n.iter_mut().for_each(|x| *x /= norm);
    let offset: f64 = n
        .iter()
        .zip(hull.point(hull.vertices(f)[0]))
        .map(|(a, b)| a * b)
        .sum();
    n.push(-offset);
    n
}

/// The volume of the hull and the areas of its facets.
fn volumes(hull: &Polytope) -> (f64, Vec<f64>) {
    let d = hull.dim;
    let (mut volume, mut areas) = (0.0, Vec::new());
    let factorial: f64 = (1..d).map(|i| i as f64).product();
    let facets: Vec<usize> = hull.facets().collect();
    let mut center = vec![0.0; d];
    for &v in facets.iter().flat_map(|&f| hull.vertices(f)) {
        let share = 1.0 / (facets.len() * d) as f64;
        center
            .iter_mut()
            .zip(&hull.x[v as usize * d..])
            .for_each(|(c, x)| *c += share * x);
    }
    let total: i32 = hull.exponents.iter().sum();
    for f in facets {
        let n = hull.scaled_normal(f);
        let base = &hull.x[hull.vertices(f)[0] as usize * d..];
        volume += n
            .iter()
            .zip(base)
            .zip(&center)
            .map(|((n, x), c)| n * (x - c))
            .sum::<f64>();
        areas.push(
            n.iter()
                .zip(&hull.exponents)
                .fold(0.0, |a: f64, (n, e)| a.hypot(ldexp(*n, total - e)))
                / factorial,
        );
    }
    (ldexp(volume / factorial / d as f64, total), areas)
}

/// How a [`ConvexHull`] is computed.
#[derive(Clone, Copy, Debug, Default)]
pub struct HullOptions {
    /// Move every coordinate at random by at most this much, or by an amount well above rounding for 0.
    pub joggle: Option<f64>,
    /// Leave this point out, such as one to ask [`ConvexHull::visible_from`] for.
    pub left_out: Option<usize>,
}

/// The convex hull of points in 2 to 16 dimensions, as simplices whose vertices are all extreme points.
///
/// The hull is that of the points as they are, without any tolerance: facets in one plane are only taken for that if they
/// are to the last digit.
#[derive(Clone)]
pub struct ConvexHull {
    hull: Polytope,
    options: HullOptions,
    volume: f64,
    area: f64,
}

impl ConvexHull {
    /// The hull of the rows of `points`. An error if they are in a hyperplane, up to rounding.
    pub fn new(points: &Array, options: HullOptions) -> Result<Self> {
        let Rows {
            mut data,
            rows,
            cols,
        } = finite_points(points, MAX_WIDTH)?;
        if let Some(size) = options.joggle {
            joggle(&mut data, cols, size);
        }
        if options.left_out.is_some_and(|p| p >= rows) {
            return Err(Error::Value(
                "the point to leave out is not one of the points".into(),
            ));
        }
        let points: Vec<u32> = (0..rows as u32)
            .filter(|&p| options.left_out != Some(p as usize))
            .collect();
        let hull = Polytope::hull(data, cols, &points)?;
        let mut out = ConvexHull {
            hull,
            options,
            volume: 0.0,
            area: 0.0,
        };
        out.finish();
        Ok(out)
    }

    fn finish(&mut self) {
        self.hull.compact();
        let (volume, areas) = volumes(&self.hull);
        (self.volume, self.area) = (volume, areas.iter().sum());
    }

    /// Adds the rows of `points`.
    pub fn add_points(&mut self, points: &Array) -> Result<()> {
        let mut points = more_points(points, self.hull.dim)?;
        if let Some(size) = self.options.joggle {
            joggle(&mut points.data, points.cols, size);
        }
        let before = self.hull.len() as u32;
        self.hull.append(&points.data);
        let new: Vec<u32> = (before..self.hull.len() as u32).collect();
        self.hull.grow(&new);
        self.finish();
        Ok(())
    }

    pub(super) fn into_polytope(self) -> Polytope {
        self.hull
    }

    /// The dimension of the points.
    pub fn dim(&self) -> usize {
        self.hull.dim
    }

    /// The volume, the area in two dimensions.
    pub fn volume(&self) -> f64 {
        self.volume
    }

    /// The area of the surface, the perimeter in two dimensions.
    pub fn area(&self) -> f64 {
        self.area
    }

    /// The vertices of the facets, of shape `(facets, dim)`.
    pub fn simplices(&self) -> Result<Array> {
        matrix(
            self.hull.verts.iter().map(|&v| v as i32).collect(),
            self.dim(),
        )
    }

    /// The facet opposite each vertex of the facets.
    pub fn neighbors(&self) -> Result<Array> {
        matrix(
            self.hull.neigh.iter().map(|&f| f as i32).collect(),
            self.dim(),
        )
    }

    /// The outward unit normal `n` and the offset `b` of each facet: points inside have `n x + b <= 0`.
    pub fn equations(&self) -> Result<Array> {
        matrix(
            self.hull
                .facets()
                .flat_map(|f| equation(&self.hull, f))
                .collect(),
            self.dim() + 1,
        )
    }

    /// The extreme points: counterclockwise in two dimensions, else ascending.
    pub fn vertices(&self) -> Vec<i32> {
        if self.dim() == 2 {
            let mut f = 0;
            // The outside is on the right of each facet.
            return (self.hull.facets())
                .map(|_| {
                    let v = self.hull.vertices(f)[0];
                    f = self.hull.neighbors(f)[0] as usize;
                    v as i32
                })
                .collect();
        }
        let mut verts: Vec<i32> = self.hull.verts.iter().map(|&v| v as i32).collect();
        verts.sort_unstable();
        verts.dedup();
        verts
    }

    /// For each facet whether the point `p` sees it, exactly.
    pub fn visible_from(&self, p: usize) -> Vec<bool> {
        let q = self.hull.query(p as u32);
        self.hull.facets().map(|f| self.hull.sees(&q, f)).collect()
    }

    /// The points that are no vertices but on the hull, up to rounding, each with the facet that it is on and the vertex
    /// of that nearest to it.
    pub fn coplanar(&self) -> Vec<[i32; 3]> {
        let vertices = self
            .vertices()
            .into_iter()
            .collect::<std::collections::HashSet<_>>();
        let points = self.hull.outside_ball().into_iter().filter(|&p| {
            !vertices.contains(&(p as i32)) && self.options.left_out != Some(p as usize)
        });
        points
            .filter_map(|p| {
                // ponytail: every point left against every facet; if that is slow for long hulls, keep the facet where
                // each point was dropped.
                let f = self.hull.facets().find(|&f| self.hull.nearly_on(f, p))?;
                let distance = |&&v: &&u32| {
                    self.hull
                        .point(v)
                        .iter()
                        .zip(self.hull.point(p))
                        .map(|(a, b)| (a - b).powi(2))
                        .sum::<f64>()
                };
                let near = self
                    .hull
                    .vertices(f)
                    .iter()
                    .min_by(|v, w| distance(v).total_cmp(&distance(w)))?;
                Some([p as i32, f as i32, *near as i32])
            })
            .collect()
    }
}

/// The intersection of halfspaces `a x + b <= 0` around a point inside: the dual of the convex hull of the points
/// `-a / (a x0 + b)`.
#[derive(Clone)]
pub struct HalfspaceIntersection {
    hull: ConvexHull,
    interior: Vec<f64>,
    /// The simplices of each face of the dual hull, the largest first.
    faces: Vec<Vec<usize>>,
    /// Whether simplices in one plane, up to rounding, are one face.
    merge: bool,
}

impl HalfspaceIntersection {
    /// The rows of `halfspaces` are `[a, b]`. Unless `merge` is false, more than `dim` planes through one point, up to
    /// rounding, give it once.
    pub fn new(
        halfspaces: &Array,
        interior: &[f64],
        joggle: Option<f64>,
        merge: bool,
    ) -> Result<Self> {
        let dual = dual_points(halfspaces, interior)?;
        let options = HullOptions {
            joggle,
            left_out: None,
        };
        let hull = ConvexHull::new(&dual, options)?;
        let mut out = HalfspaceIntersection {
            hull,
            interior: interior.to_vec(),
            faces: Vec::new(),
            merge,
        };
        out.finish();
        Ok(out)
    }

    /// Adds more halfspaces, which have to contain the point too.
    pub fn add_halfspaces(&mut self, halfspaces: &Array) -> Result<()> {
        self.hull
            .add_points(&dual_points(halfspaces, &self.interior)?)?;
        self.finish();
        Ok(())
    }

    fn finish(&mut self) {
        let hull = &self.hull.hull;
        let areas = volumes(hull).1;
        let group = hull.groups(|f, g| self.merge && hull.nearly_flat(f, g));
        let mut faces: Vec<Vec<usize>> = vec![Vec::new(); group.len()];
        for (f, &g) in group.iter().enumerate() {
            faces[g as usize].push(f);
        }
        faces.retain(|face| !face.is_empty());
        for face in &mut faces {
            face.sort_unstable_by(|&f, &g| areas[g].total_cmp(&areas[f]));
        }
        self.faces = faces;
    }

    /// The hull of [`HalfspaceIntersection::dual_points`].
    pub fn dual(&self) -> &ConvexHull {
        &self.hull
    }

    /// The corners, one for each of the [`HalfspaceIntersection::dual_facets`].
    pub fn intersections(&self) -> Result<Array> {
        let hull = &self.hull.hull;
        let corner = |face: &Vec<usize>| {
            let n = hull.raw_normal(face[0]);
            let offset: f64 = n
                .iter()
                .zip(hull.point(hull.vertices(face[0])[0]))
                .map(|(a, b)| a * b)
                .sum();
            n.into_iter()
                .zip(&self.interior)
                .map(move |(n, x)| n / offset + x)
                .collect::<Vec<_>>()
        };
        matrix(self.faces.iter().flat_map(corner).collect(), hull.dim)
    }

    pub fn dual_points(&self) -> Result<Array> {
        matrix(self.hull.hull.raw.clone(), self.hull.dim())
    }

    /// The halfspaces whose planes meet in each corner.
    pub fn dual_facets(&self) -> Vec<Vec<i32>> {
        let verts = |face: &Vec<usize>| {
            let mut all: Vec<i32> = Vec::new();
            for &v in face.iter().flat_map(|&f| self.hull.hull.vertices(f)) {
                if !all.contains(&(v as i32)) {
                    all.push(v as i32);
                }
            }
            all
        };
        self.faces.iter().map(verts).collect()
    }

    /// The unit normals and offsets of the faces of the dual hull.
    pub fn dual_equations(&self) -> Result<Array> {
        let rows = self
            .faces
            .iter()
            .flat_map(|face| equation(&self.hull.hull, face[0]));
        matrix(rows.collect(), self.hull.dim() + 1)
    }
}

fn dual_points(halfspaces: &Array, interior: &[f64]) -> Result<Array> {
    let d = interior.len();
    let Rows { data, rows, cols } = Rows::new(halfspaces)?;
    if cols != d + 1 {
        return Err(Error::Value(
            "halfspaces need one column more than the interior point has".into(),
        ));
    }
    if rows > 0 && d < 2 {
        return Err(Error::Value("Need at least 2-D data".into()));
    }
    if data.iter().chain(interior).any(|x| x.is_nan()) {
        return Err(Error::Value("Points cannot contain NaN".into()));
    }
    let mut dual = Vec::with_capacity(rows * d);
    for row in data.chunks_exact(cols) {
        let distance = row.iter().zip(interior).map(|(a, x)| a * x).sum::<f64>() + row[d];
        // A NaN from infinite numbers is no point inside either.
        if distance.is_nan() || distance >= 0.0 {
            return Err(Error::Runtime(format!(
                "feasible point is not clearly inside halfspace: {row:?}"
            )));
        }
        dual.extend(row[..d].iter().map(|a| -a / distance));
    }
    matrix(dual, d)
}
