use firthmodels::Tail;
use pyo3::exceptions::PyValueError;
use pyo3::{PyErr, pyclass, pymethods};

use crate::{fit_status_name, inference_status_name};

#[pyclass(frozen, module = "firthmodels._core")]
pub struct LrtResult(pub firthmodels::LrtResult);

#[pymethods]
impl LrtResult {
    #[getter]
    const fn chi_squared(&self) -> f64 {
        self.0.chi_squared()
    }

    #[getter]
    const fn p_value(&self) -> f64 {
        self.0.p_value()
    }

    #[getter]
    const fn degrees_of_freedom(&self) -> usize {
        self.0.degrees_of_freedom()
    }

    #[getter]
    const fn status(&self) -> &'static str {
        inference_status_name(self.0.status())
    }

    #[getter]
    fn fit_status(&self) -> Option<&'static str> {
        self.0.fit_status().map(fit_status_name)
    }
}

#[pyclass(frozen, module = "firthmodels._core")]
pub struct ProfileBound(pub firthmodels::ProfileBound);

#[pymethods]
impl ProfileBound {
    #[getter]
    const fn bound(&self) -> f64 {
        self.0.bound()
    }

    #[getter]
    const fn status(&self) -> &'static str {
        inference_status_name(self.0.status())
    }

    #[getter]
    const fn iterations(&self) -> usize {
        self.0.iterations()
    }
}

pub fn parse_tail(name: &str) -> Result<Tail, PyErr> {
    match name {
        "lower" => Ok(Tail::Lower),
        "upper" => Ok(Tail::Upper),
        _ => Err(PyValueError::new_err(format!(
            "tail must be 'lower' or 'upper', got '{name}'"
        ))),
    }
}
