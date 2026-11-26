//! The `firthmodels._core` extension module.
//!
//! The GIL is released, so a caller must not write to an array while a call is running.

mod cox;
mod inference;
mod logistic;

use firthmodels::{Error, FitStatus, InferenceStatus, MatrixView, NewtonOptions};
use numpy::{Element, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::types::{PyDict, PyDictMethods};
use pyo3::{Bound, PyErr, Python};

pyo3::import_exception!(numpy.linalg, LinAlgError);

#[pyo3::pymodule]
mod _core {
    #[pymodule_export]
    use crate::cox::{CoxData, CoxFit, concordance_index};
    #[pymodule_export]
    use crate::inference::{LrtResult, ProfileBound};
    #[pymodule_export]
    use crate::logistic::{LogisticData, LogisticFit};
}

/// Converts a crate error to `ValueError` for invalid input or to `LinAlgError` for a numerical
/// failure.
fn to_py_err(error: Error) -> PyErr {
    let message = error.to_string();
    match error {
        Error::InvalidDimensions(_) | Error::InvalidInput(_) => PyValueError::new_err(message),
        Error::RankDeficient { .. }
        | Error::IllConditionedDesign
        | Error::NotPositiveDefinite
        | Error::SingularSystem
        | Error::NonFinite => LinAlgError::new_err(message),
        _ => PyRuntimeError::new_err(message),
    }
}

fn vector<'a, T: Element>(
    array: &'a PyReadonlyArray1<'_, T>,
    name: &str,
) -> Result<&'a [T], PyErr> {
    array
        .as_slice()
        .map_err(|_| PyValueError::new_err(format!("{name} must be contiguous and aligned")))
}

/// Wraps a C- or F-contiguous matrix without copying it.
fn matrix<'a>(array: &'a PyReadonlyArray2<'_, f64>, name: &str) -> Result<MatrixView<'a>, PyErr> {
    let data = array.as_slice().map_err(|_| {
        PyValueError::new_err(format!("{name} must be C- or F-contiguous and aligned"))
    })?;
    let &[nrows, ncols] = array.shape() else {
        unreachable!("a two-dimensional array has two dimensions")
    };
    if array.is_c_contiguous() {
        MatrixView::from_row_major(data, nrows, ncols)
    } else {
        MatrixView::from_column_major(data, nrows, ncols)
    }
    .map_err(to_py_err)
}

/// Packs fit options into a dict matching the keyword arguments of `fit`.
fn options_dict<'py>(
    py: Python<'py>,
    penalty_weight: f64,
    solver: NewtonOptions,
) -> Result<Bound<'py, PyDict>, PyErr> {
    let options = PyDict::new(py);
    options.set_item("penalty_weight", penalty_weight)?;
    options.set_item("max_iterations", solver.max_iterations)?;
    options.set_item("max_step", solver.max_step)?;
    options.set_item("max_half_steps", solver.max_half_steps)?;
    options.set_item("gradient_tolerance", solver.gradient_tolerance)?;
    options.set_item("step_tolerance", solver.step_tolerance)?;
    Ok(options)
}

const fn fit_status_name(status: FitStatus) -> &'static str {
    match status {
        FitStatus::Converged => "converged",
        FitStatus::StepHalvingFailed => "step_halving_failed",
        FitStatus::MaximumIterations => "maximum_iterations",
    }
}

const fn inference_status_name(status: InferenceStatus) -> &'static str {
    match status {
        InferenceStatus::Valid => "valid",
        InferenceStatus::FullFitNonconvergence => "full_fit_nonconvergence",
        InferenceStatus::ConstrainedFitNonconvergence => "constrained_fit_nonconvergence",
        InferenceStatus::NonFiniteLikelihood => "non_finite_likelihood",
        InferenceStatus::ProfileBoundNonconvergence => "profile_bound_nonconvergence",
        InferenceStatus::ProfileBoundWrongSide => "profile_bound_wrong_side",
        _ => "unknown",
    }
}
