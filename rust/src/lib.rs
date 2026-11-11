//! The `firthmodels._core` extension module.
//!
//! The GIL is released, so a caller must not write to an array while a call is running.

mod inference;
mod logistic;

use firthmodels::{Error, FitStatus, InferenceStatus, MatrixView};
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::PyErr;
use pyo3::exceptions::{PyRuntimeError, PyValueError};

pyo3::import_exception!(numpy.linalg, LinAlgError);

#[pyo3::pymodule]
mod _core {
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

fn vector<'a>(array: &'a PyReadonlyArray1<'_, f64>, name: &str) -> Result<&'a [f64], PyErr> {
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
