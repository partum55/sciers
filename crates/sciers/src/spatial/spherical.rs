//! Voronoi diagrams on spheres, following SciPy's `_spherical_voronoi.py`. See `THIRD_PARTY.md`.

use std::f64::consts::PI;

use numers::{Array, Error, Result};

use super::distance::Rows;
use super::hull::matrix;
use super::polytope::Polytope;
use super::{ConvexHull, HullOptions, KdTree, KdTreeOptions, Search};
use crate::linalg::svdvals;

/// The Voronoi diagram of points on a sphere: for each point the region of the sphere that is nearer to it than to all others.
///
/// The facets of the convex hull of the points are the triangles of their Delaunay triangulation on the sphere, and the
/// normals of the facets go through their centers.
#[derive(Clone)]
pub struct SphericalVoronoi {
    hull: Polytope,
    radius: f64,
    /// The unit vectors from the center of the sphere to the vertices, one for each facet of the hull.
    normals: Vec<f64>,
    regions: Vec<Vec<usize>>,
}

impl SphericalVoronoi {
    /// The diagram of the rows of `points`, which are on the sphere of this radius and center and different from each other,
    /// both by `threshold` times the radius.
    pub fn new(points: &Array, radius: f64, center: &[f64], threshold: f64) -> Result<Self> {
        let Rows {
            mut data,
            rows,
            cols,
        } = Rows::new(points)?;
        let error = |message: &str| Err(Error::Value(message.into()));
        if rows == 0 {
            return error("No points given");
        }
        if center.len() != cols {
            return error("the center needs one coordinate for each dimension of the points");
        }
        if !data
            .iter()
            .chain(center)
            .chain([&radius, &threshold])
            .all(|x| x.is_finite())
        {
            return error("points, center, radius and threshold must be finite");
        }
        let tolerance = threshold * radius;
        data.chunks_exact_mut(cols)
            .for_each(|p| p.iter_mut().zip(center).for_each(|(x, c)| *x -= c));
        let edges = data
            .chunks_exact(cols)
            .flat_map(|p| p.iter().zip(&data).map(|(x, y)| x - y))
            .collect();
        let rank = match svdvals(&matrix(edges, cols)?)?.to_vec::<f64>() {
            Some(s) => s.iter().filter(|&&s| s > tolerance).count(),
            None => 0,
        };
        if rank < cols {
            return Err(Error::Value(format!(
                "Rank of input points must be at least {cols}"
            )));
        }
        let points = matrix(data.clone(), cols)?;
        if !KdTree::new(&points, &KdTreeOptions::default())?
            .query_pairs(tolerance, Search::default())?
            .is_empty()
        {
            return error("Duplicate generators present.");
        }
        let off = |p: &[f64]| (p.iter().fold(0.0, |a: f64, x| a.hypot(*x)) - radius).abs();
        if data.chunks_exact(cols).map(off).fold(0.0, f64::max) >= tolerance {
            return error("Radius inconsistent with generators.");
        }
        let hull = ConvexHull::new(&points, HullOptions::default())?;
        let normals = hull.equations()?.to_vec::<f64>().unwrap_or_default();
        let normals = normals
            .chunks_exact(cols + 1)
            .flat_map(|n| &n[..cols])
            .copied()
            .collect();
        let hull = hull.into_polytope();
        let mut regions = vec![Vec::new(); rows];
        for f in hull.facets() {
            hull.vertices(f)
                .iter()
                .for_each(|&v| regions[v as usize].push(f));
        }
        Ok(SphericalVoronoi {
            hull,
            radius,
            normals,
            regions,
        })
    }

    /// The vertices, relative to the center of the sphere.
    pub fn vertices(&self) -> Result<Array> {
        matrix(
            self.normals.iter().map(|x| x * self.radius).collect(),
            self.hull.dim,
        )
    }

    /// The points around each vertex.
    pub fn simplices(&self) -> Result<Array> {
        matrix(
            self.hull.verts.iter().map(|&v| v as i32).collect(),
            self.hull.dim,
        )
    }

    /// The vertices of the region of each point.
    pub fn regions(&self) -> &[Vec<usize>] {
        &self.regions
    }

    /// Orders the vertices of each region as they come around its point. Only in three dimensions.
    pub fn sort_regions(&mut self) -> Result<()> {
        if self.hull.dim != 3 {
            return Err(Error::Type(
                "Only supported for three-dimensional point sets".into(),
            ));
        }
        for (p, region) in self.regions.iter_mut().enumerate() {
            if let Some(&first) = region.first() {
                *region = self.hull.around(first, &[p as u32]);
            }
        }
        Ok(())
    }

    /// The areas of the regions of each point in three dimensions. In two dimensions the lengths of the
    /// arcs between the two points of each simplex.
    pub fn areas(&self) -> Result<Vec<f64>> {
        let d = self.hull.dim;
        let vertex = |f: usize| &self.normals[f * d..(f + 1) * d];
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        match d {
            2 => Ok(self
                .hull
                .facets()
                .map(|f| {
                    let [p, q] = [0, 1].map(|i| self.hull.point(self.hull.vertices(f)[i]));
                    let squares = p.iter().zip(q).map(|(a, b)| (a - b).powi(2)).sum::<f64>();
                    let angle = (1.0 - squares / (2.0 * self.radius * self.radius)).acos();
                    self.radius
                        * if dot(p, vertex(f)) < 0.0 {
                            2.0 * PI - angle
                        } else {
                            angle
                        }
                })
                .collect()),
            3 => Ok((self.regions.iter().enumerate())
                .map(|(i, region)| {
                    let around = |&first: &usize| self.hull.around(first, &[i as u32]);
                    let region = region.first().map(around).unwrap_or_default();
                    let p: Vec<f64> = self
                        .hull
                        .point(i as u32)
                        .iter()
                        .map(|x| x / self.radius)
                        .collect();
                    // The triangles of the point and two vertices next to each other, by the formula of A. van Oosterom and
                    // J. Strackee, "The Solid Angle of a Plane Triangle" (1983).
                    let angle = |k: usize| {
                        let (a, b) = (
                            vertex(region[k]),
                            vertex(region[(k + region.len() - 1) % region.len()]),
                        );
                        let triple = p[0] * (a[1] * b[2] - a[2] * b[1])
                            + p[1] * (a[2] * b[0] - a[0] * b[2])
                            + p[2] * (a[0] * b[1] - a[1] * b[0]);
                        (2.0 * triple.atan2(1.0 + dot(&p, a) + dot(a, b) + dot(b, &p))).abs()
                    };
                    (0..region.len()).map(angle).sum::<f64>() * self.radius * self.radius
                })
                .collect()),
            _ => Err(Error::Type(
                "Only supported for 2D and 3D point sets".into(),
            )),
        }
    }
}
