//! `sciers._sciers`: the Python face of the `sciers` core. There is no `unsafe` code.
#![forbid(unsafe_code)]

mod blas;
mod bridge;
mod caller;
mod cluster;
mod constants;
mod csgraph;
mod elementwise;
mod error;
mod fft;
mod fftpack;
mod integrate;
mod integrate_bvp;
mod integrate_ode;
mod integrate_vec;
mod interpolate;
mod interpolate_more;
mod interpolative;
mod io;
mod lapack;
mod linalg;
mod ndimage;
mod optimize;
mod optimize_free;
mod optimize_global;
mod optimize_linear;
mod optimize_roots;
mod optimize_trust;
mod schur;
mod signal;
mod sparse;
mod sparse_direct;
mod sparse_eigen;
mod sparse_iterative;
mod spatial;
mod spatial_hull;
mod special;
mod stats_distributions;
mod stats_distributions_sampling;
mod stats_statistics;
mod stats_statistics_hypothesis;
mod stats_statistics_qmc;
mod structured;
mod transform;

use pyo3::prelude::*;

#[pymodule]
fn _sciers(m: &Bound<'_, PyModule>) -> PyResult<()> {
    sciers::sequential_faer();
    // The crate's version, as Python spells pre-releases: `0.1.0-rc.1` is `0.1.0rc1`.
    let version = env!("CARGO_PKG_VERSION")
        .replace("-alpha.", "a")
        .replace("-beta.", "b")
        .replace("-rc.", "rc");
    m.add("__version__", version)?;
    m.add("_blas", blas::module(m.py())?)?;
    m.add("_lapack", lapack::module(m.py())?)?;
    m.add("_interpolative", interpolative::module(m.py())?)?;
    m.add("_cluster", cluster::module(m.py())?)?;
    m.add("_constants", constants::module(m.py())?)?;
    m.add("_elementwise", elementwise::module(m.py())?)?;
    m.add("_fft", fft::module(m.py())?)?;
    m.add("_fftpack", fftpack::module(m.py())?)?;
    m.add("_integrate", integrate::module(m.py())?)?;
    m.add("_integrate_ode", integrate_ode::module(m.py())?)?;
    m.add("_integrate_bvp", integrate_bvp::module(m.py())?)?;
    m.add("_integrate_vec", integrate_vec::module(m.py())?)?;
    m.add("_interpolate", interpolate::module(m.py())?)?;
    m.add("_interpolate_more", interpolate_more::module(m.py())?)?;
    m.add("_io", io::module(m.py())?)?;
    m.add("_linalg", linalg::module(m.py())?)?;
    m.add("_ndimage", ndimage::module(m.py())?)?;
    m.add("_optimize", optimize::module(m.py())?)?;
    m.add("_signal", signal::module(m.py())?)?;
    m.add("_spatial", spatial::module(m.py())?)?;
    m.add("_hull", spatial_hull::module(m.py())?)?;
    m.add("_special", special::module(m.py())?)?;
    m.add("_stats_distributions", stats_distributions::module(m.py())?)?;
    m.add(
        "_stats_sampling",
        stats_distributions_sampling::module(m.py())?,
    )?;
    m.add("_stats_statistics", stats_statistics::module(m.py())?)?;
    m.add("_transform", transform::module(m.py())?)?;
    m.add("_csgraph", csgraph::module(m.py())?)?;
    m.add("_schur", schur::module(m.py())?)?;
    m.add("_sparse", sparse::module(m.py())?)?;
    m.add("_sparse_direct", sparse_direct::module(m.py())?)?;
    m.add("_sparse_eigen", sparse_eigen::module(m.py())?)?;
    m.add("_sparse_iterative", sparse_iterative::module(m.py())?)?;
    m.add("_structured", structured::module(m.py())?)?;
    Ok(())
}
