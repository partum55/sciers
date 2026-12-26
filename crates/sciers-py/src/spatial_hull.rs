//! `sciers._sciers._hull`: hulls, triangulations and what is built on them, for `sciers/spatial/_qhull.py`.

use numers::Array;
use pyo3::prelude::*;
use sciers::spatial;

use crate::bridge::{Arg, to_python};
use crate::error::to_py;

type Object<'py> = PyResult<Bound<'py, PyAny>>;

/// Runs `f` without the GIL.
fn run<T: Send>(py: Python<'_>, f: impl FnOnce() -> numers::Result<T> + Send) -> PyResult<T> {
    py.detach(f).map_err(|e| to_py(py, e))
}

fn array<'py, T: numers::dtype::Item>(py: Python<'py>, x: Vec<T>, shape: &[usize]) -> Object<'py> {
    to_python(py, Array::from_vec(x, shape).map_err(|e| to_py(py, e))?)
}

fn matrix(py: Python<'_>, x: numers::Result<Array>) -> Object<'_> {
    to_python(py, x.map_err(|e| to_py(py, e))?)
}

#[pyclass(module = "sciers._sciers")]
struct ConvexHull(spatial::ConvexHull);

#[pymethods]
impl ConvexHull {
    #[new]
    fn new(
        py: Python<'_>,
        points: Arg,
        joggle: Option<f64>,
        left_out: Option<usize>,
    ) -> PyResult<Self> {
        let options = spatial::HullOptions { joggle, left_out };
        run(py, || spatial::ConvexHull::new(&points.0, options)).map(Self)
    }

    fn add_points(&mut self, py: Python<'_>, points: Arg) -> PyResult<()> {
        run(py, || self.0.add_points(&points.0))
    }

    fn simplices<'py>(&self, py: Python<'py>) -> Object<'py> {
        matrix(py, self.0.simplices())
    }

    fn neighbors<'py>(&self, py: Python<'py>) -> Object<'py> {
        matrix(py, self.0.neighbors())
    }

    fn equations<'py>(&self, py: Python<'py>) -> Object<'py> {
        matrix(py, self.0.equations())
    }

    fn vertices<'py>(&self, py: Python<'py>) -> Object<'py> {
        let x = self.0.vertices();
        let n = x.len();
        array(py, x, &[n])
    }

    fn coplanar<'py>(&self, py: Python<'py>) -> Object<'py> {
        let x = self.0.coplanar();
        array(py, x.concat(), &[x.len(), 3])
    }

    fn visible_from<'py>(&self, py: Python<'py>, point: usize) -> Object<'py> {
        let x: Vec<u8> = (self.0.visible_from(point).into_iter())
            .map(u8::from)
            .collect();
        let n = x.len();
        array(py, x, &[n])
    }

    fn volume_area(&self) -> (f64, f64) {
        (self.0.volume(), self.0.area())
    }
}

#[pyclass(module = "sciers._sciers")]
struct Halfspaces(spatial::HalfspaceIntersection);

#[pymethods]
impl Halfspaces {
    #[new]
    fn new(
        py: Python<'_>,
        halfspaces: Arg,
        interior: Vec<f64>,
        joggle: Option<f64>,
        merge: bool,
    ) -> PyResult<Self> {
        let new = spatial::HalfspaceIntersection::new;
        run(py, || new(&halfspaces.0, &interior, joggle, merge)).map(Self)
    }

    fn add_halfspaces(&mut self, py: Python<'_>, halfspaces: Arg) -> PyResult<()> {
        run(py, || self.0.add_halfspaces(&halfspaces.0))
    }

    fn intersections<'py>(&self, py: Python<'py>) -> Object<'py> {
        matrix(py, self.0.intersections())
    }

    fn dual_points<'py>(&self, py: Python<'py>) -> Object<'py> {
        matrix(py, self.0.dual_points())
    }

    fn dual_equations<'py>(&self, py: Python<'py>) -> Object<'py> {
        matrix(py, self.0.dual_equations())
    }

    fn dual_facets(&self) -> Vec<Vec<i32>> {
        self.0.dual_facets()
    }

    fn volume_area(&self) -> (f64, f64) {
        (self.0.dual().volume(), self.0.dual().area())
    }
}

type Diagram<'py> = (
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Vec<Vec<i32>>,
    Vec<Vec<i32>>,
    Bound<'py, PyAny>,
);

#[pyclass(module = "sciers._sciers")]
pub struct Delaunay(pub spatial::Delaunay);

#[pymethods]
impl Delaunay {
    #[new]
    fn new(
        py: Python<'_>,
        points: Arg,
        furthest_site: bool,
        joggle: Option<f64>,
    ) -> PyResult<Self> {
        run(py, || {
            spatial::Delaunay::new(&points.0, furthest_site, joggle)
        })
        .map(Self)
    }

    fn add_points(&mut self, py: Python<'_>, points: Arg) -> PyResult<()> {
        run(py, || self.0.add_points(&points.0))
    }

    fn simplices<'py>(&self, py: Python<'py>) -> Object<'py> {
        let shape = [self.0.len(), self.0.dim() + 1];
        array(py, self.0.simplices().to_vec(), &shape)
    }

    fn neighbors<'py>(&self, py: Python<'py>) -> Object<'py> {
        let shape = [self.0.len(), self.0.dim() + 1];
        array(py, self.0.neighbors().to_vec(), &shape)
    }

    fn equations<'py>(&self, py: Python<'py>, scale: f64, shift: f64) -> Object<'py> {
        let shape = [self.0.len(), self.0.dim() + 2];
        array(py, run(py, || Ok(self.0.equations(scale, shift)))?, &shape)
    }

    fn paraboloid(&self, highest: f64) -> (f64, f64) {
        self.0.paraboloid(highest)
    }

    /// Rows of a point equal to a vertex, a simplex of the vertex, and the vertex.
    fn equal_points<'py>(&self, py: Python<'py>) -> Object<'py> {
        let at = self.0.vertex_to_simplex();
        let row = |&(p, v): &(u32, u32)| [p as i32, at[v as usize], v as i32];
        let x: Vec<i32> = self.0.equal_points().iter().flat_map(row).collect();
        let n = x.len() / 3;
        array(py, x, &[n, 3])
    }

    fn transform<'py>(&self, py: Python<'py>) -> Object<'py> {
        let d = self.0.dim();
        let x = run(py, || Ok(self.0.transform().to_vec()))?;
        array(py, x, &[self.0.len(), d + 1, d])
    }

    fn vertex_to_simplex<'py>(&self, py: Python<'py>) -> Object<'py> {
        array(py, self.0.vertex_to_simplex().to_vec(), &[self.0.npoints()])
    }

    fn vertex_neighbors<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let (starts, vertices) = self.0.vertex_neighbors();
        Ok((
            array(py, starts.to_vec(), &[starts.len()])?,
            array(py, vertices.to_vec(), &[vertices.len()])?,
        ))
    }

    fn convex_hull<'py>(&self, py: Python<'py>) -> Object<'py> {
        let (x, d) = (self.0.convex_hull(), self.0.dim());
        let n = x.len() / d;
        array(py, x, &[n, d])
    }

    fn find_simplices<'py>(&self, py: Python<'py>, x: Vec<f64>, tolerance: f64) -> Object<'py> {
        let x = run(py, || Ok(self.0.find_simplices(&x, tolerance)))?;
        let n = x.len();
        array(py, x, &[n])
    }

    /// Of the Voronoi diagram.
    fn region_means<'py>(&self, py: Python<'py>) -> Object<'py> {
        let x = run(py, || Ok(self.0.voronoi().region_means()))?;
        array(py, x, &[self.0.npoints(), self.0.dim()])
    }

    /// `(vertices, ridge_points, ridge_vertices, regions, point_region)`.
    fn voronoi<'py>(&self, py: Python<'py>) -> PyResult<Diagram<'py>> {
        let v = run(py, || Ok(self.0.voronoi()))?;
        let d = self.0.dim();
        let (n, ridges, points) = (
            v.vertices.len() / d,
            v.ridge_points.len(),
            v.point_region.len(),
        );
        Ok((
            array(py, v.vertices, &[n, d])?,
            array(py, v.ridge_points.concat(), &[ridges, 2])?,
            v.ridge_vertices,
            v.regions,
            array(py, v.point_region, &[points])?,
        ))
    }
}

#[pyclass(module = "sciers._sciers")]
struct SphericalVoronoi(spatial::SphericalVoronoi);

#[pymethods]
impl SphericalVoronoi {
    #[new]
    fn new(
        py: Python<'_>,
        points: Arg,
        radius: f64,
        center: Vec<f64>,
        threshold: f64,
    ) -> PyResult<Self> {
        run(py, || {
            spatial::SphericalVoronoi::new(&points.0, radius, &center, threshold)
        })
        .map(Self)
    }

    fn vertices<'py>(&self, py: Python<'py>) -> Object<'py> {
        matrix(py, self.0.vertices())
    }

    fn simplices<'py>(&self, py: Python<'py>) -> Object<'py> {
        matrix(py, self.0.simplices())
    }

    fn regions(&self) -> Vec<Vec<usize>> {
        self.0.regions().to_vec()
    }

    fn sort_regions(&mut self, py: Python<'_>) -> PyResult<()> {
        self.0.sort_regions().map_err(|e| to_py(py, e))
    }

    fn areas<'py>(&self, py: Python<'py>) -> Object<'py> {
        let x = self.0.areas().map_err(|e| to_py(py, e))?;
        let n = x.len();
        array(py, x, &[n])
    }
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_hull")?;
    m.add_class::<ConvexHull>()?;
    m.add_class::<Halfspaces>()?;
    m.add_class::<Delaunay>()?;
    m.add_class::<SphericalVoronoi>()?;
    Ok(m)
}
