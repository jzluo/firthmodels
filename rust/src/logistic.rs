use firthmodels::{LogisticOptions, NewtonOptions, ProfileOptions};
use numpy::ndarray::{Array2, ShapeBuilder};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::types::{PyDict, PyDictMethods};
use pyo3::{Bound, PyErr, Python, pyclass, pymethods};

use crate::inference::{LrtResult, ProfileBound, parse_tail};
use crate::{fit_status_name, matrix, to_py_err, vector};

type LogisticInputs<'py> = (
    Bound<'py, PyArray2<f64>>,
    bool,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyDict>,
);

#[pyclass(frozen, module = "firthmodels._core")]
pub struct LogisticData(firthmodels::LogisticData);

#[pymethods]
impl LogisticData {
    /// Copies `features` and appends a column of ones for the intercept.
    #[new]
    fn new(py: Python<'_>, features: PyReadonlyArray2<'_, f64>) -> Result<Self, PyErr> {
        let features = matrix(&features, "features")?;
        py.detach(|| firthmodels::LogisticData::new(features))
            .map(Self)
            .map_err(to_py_err)
    }

    /// Copies `features` without an intercept column.
    #[staticmethod]
    fn without_intercept(
        py: Python<'_>,
        features: PyReadonlyArray2<'_, f64>,
    ) -> Result<Self, PyErr> {
        let features = matrix(&features, "features")?;
        py.detach(|| firthmodels::LogisticData::without_intercept(features))
            .map(Self)
            .map_err(to_py_err)
    }

    #[pyo3(signature = (
        response,
        sample_weight,
        offset,
        *,
        penalty_weight,
        max_iterations,
        max_step,
        max_half_steps,
        gradient_tolerance,
        step_tolerance,
    ))]
    #[expect(clippy::too_many_arguments)]
    fn fit(
        &self,
        py: Python<'_>,
        response: PyReadonlyArray1<'_, f64>,
        sample_weight: Option<PyReadonlyArray1<'_, f64>>,
        offset: Option<PyReadonlyArray1<'_, f64>>,
        penalty_weight: f64,
        max_iterations: usize,
        max_step: f64,
        max_half_steps: usize,
        gradient_tolerance: f64,
        step_tolerance: f64,
    ) -> Result<LogisticFit, PyErr> {
        let response = vector(&response, "response")?;
        let sample_weight = sample_weight
            .as_ref()
            .map(|array| vector(array, "sample_weight"))
            .transpose()?;
        let offset = offset
            .as_ref()
            .map(|array| vector(array, "offset"))
            .transpose()?;
        let options = LogisticOptions {
            penalty_weight,
            solver: NewtonOptions {
                max_iterations,
                max_step,
                max_half_steps,
                gradient_tolerance,
                step_tolerance,
            },
        };
        let data = &self.0;
        py.detach(|| {
            let mut model = data.model(response).options(options);
            if let Some(sample_weight) = sample_weight {
                model = model.sample_weight(sample_weight);
            }
            if let Some(offset) = offset {
                model = model.offset(offset);
            }
            model.fit()
        })
        .map(LogisticFit)
        .map_err(to_py_err)
    }
}

/// A fitted logistic regression.
#[pyclass(frozen, module = "firthmodels._core")]
pub struct LogisticFit(firthmodels::LogisticFit);

#[pymethods]
impl LogisticFit {
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.0.coefficients())
    }

    #[getter]
    fn intercept(&self) -> f64 {
        self.0.intercept()
    }

    #[getter]
    fn log_likelihood(&self) -> f64 {
        self.0.log_likelihood()
    }

    #[getter]
    fn iterations(&self) -> usize {
        self.0.iterations()
    }

    #[getter]
    fn status(&self) -> &'static str {
        fit_status_name(self.0.status())
    }

    #[getter]
    fn standard_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.0.standard_errors())
    }

    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.0.p_values())
    }

    /// The inverse Fisher information, or None if the fit did not converge or the information is
    /// singular.
    #[getter]
    fn covariance<'py>(&self, py: Python<'py>) -> Result<Option<Bound<'py, PyArray2<f64>>>, PyErr> {
        let k = self.0.parameters().len();
        self.0
            .covariance()
            .map(|covariance| PyArray1::from_slice(py, covariance).reshape([k, k]))
            .transpose()
    }

    /// Copies the inputs of the fit as `(features, has_intercept, response, sample_weight,
    /// offset, options)`. The keys of `options` are the keyword arguments of `LogisticData.fit`.
    fn inputs<'py>(&self, py: Python<'py>) -> Result<LogisticInputs<'py>, PyErr> {
        let data = self.0.data();
        let features = Array2::from_shape_vec(
            (data.nrows(), data.n_features()).f(),
            data.features_column_major(),
        )
        .expect("the copy has nrows * n_features entries")
        .into_pyarray(py);
        let LogisticOptions {
            penalty_weight,
            solver,
        } = self.0.options();
        let options = PyDict::new(py);
        options.set_item("penalty_weight", penalty_weight)?;
        options.set_item("max_iterations", solver.max_iterations)?;
        options.set_item("max_step", solver.max_step)?;
        options.set_item("max_half_steps", solver.max_half_steps)?;
        options.set_item("gradient_tolerance", solver.gradient_tolerance)?;
        options.set_item("step_tolerance", solver.step_tolerance)?;
        Ok((
            features,
            data.has_intercept(),
            PyArray1::from_slice(py, self.0.response()),
            PyArray1::from_slice(py, self.0.sample_weight()),
            PyArray1::from_slice(py, self.0.offset()),
            options,
        ))
    }

    #[pyo3(signature = (indices, *, warm_start))]
    fn likelihood_ratio_test(
        &self,
        py: Python<'_>,
        indices: Vec<usize>,
        warm_start: bool,
    ) -> Result<LrtResult, PyErr> {
        let fit = &self.0;
        py.detach(|| fit.likelihood_ratio_test(&indices, warm_start))
            .map(LrtResult)
            .map_err(to_py_err)
    }

    #[pyo3(signature = (index, tail, *, alpha, max_iterations, tolerance))]
    fn profile_confidence_bound(
        &self,
        py: Python<'_>,
        index: usize,
        tail: &str,
        alpha: f64,
        max_iterations: usize,
        tolerance: f64,
    ) -> Result<ProfileBound, PyErr> {
        let tail = parse_tail(tail)?;
        let options = ProfileOptions {
            max_iterations,
            tolerance,
        };
        let fit = &self.0;
        py.detach(|| fit.profile_confidence_bound(index, tail, alpha, options))
            .map(ProfileBound)
            .map_err(to_py_err)
    }
}
