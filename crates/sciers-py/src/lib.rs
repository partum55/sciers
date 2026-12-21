//! `sciers._sciers`: the Python face of the `sciers` core.
#![deny(unsafe_code)]

use pyo3::prelude::*;

#[pymodule]
fn _sciers(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // The crate's version, as Python spells pre-releases: `0.1.0-rc.1` is `0.1.0rc1`.
    let version = env!("CARGO_PKG_VERSION")
        .replace("-alpha.", "a")
        .replace("-beta.", "b")
        .replace("-rc.", "rc");
    m.add("__version__", version)?;
    Ok(())
}
