//! `sciers._sciers`: the Python face of the `sciers` core. Only `bridge` may use `unsafe`.
#![deny(unsafe_code)]

#[allow(unsafe_code)]
mod bridge;
mod caller;
mod error;
mod integrate;
mod interpolate;
mod linalg;
mod optimize;
mod special;

use pyo3::prelude::*;

#[pymodule]
fn _sciers(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // The crate's version, as Python spells pre-releases: `0.1.0-rc.1` is `0.1.0rc1`.
    let version = env!("CARGO_PKG_VERSION")
        .replace("-alpha.", "a")
        .replace("-beta.", "b")
        .replace("-rc.", "rc");
    m.add("__version__", version)?;
    m.add("_integrate", integrate::module(m.py())?)?;
    m.add("_interpolate", interpolate::module(m.py())?)?;
    m.add("_linalg", linalg::module(m.py())?)?;
    m.add("_optimize", optimize::module(m.py())?)?;
    m.add("_special", special::module(m.py())?)?;
    Ok(())
}
