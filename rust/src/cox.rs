use firthmodels::{CoxOptions, NewtonOptions, ProfileOptions};
use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::types::PyDict;
use pyo3::{Bound, PyErr, Python, pyclass, pyfunction, pymethods};

use crate::inference::{LrtResult, ProfileBound, parse_tail};
use crate::{fit_status_name, matrix, options_dict, to_py_err, vector};

type CoxInputs<'py> = (
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<bool>>,
    Option<Bound<'py, PyArray1<f64>>>,
    Option<Bound<'py, PyArray1<f64>>>,
    Bound<'py, PyDict>,
);

#[pyclass(frozen, module = "firthmodels._core")]
pub struct CoxData(firthmodels::CoxData);

#[pymethods]
impl CoxData {
    /// Copies the samples, sorted by descending time.
    #[new]
    fn new(
        py: Python<'_>,
        features: PyReadonlyArray2<'_, f64>,
        time: PyReadonlyArray1<'_, f64>,
        event: PyReadonlyArray1<'_, bool>,
    ) -> Result<Self, PyErr> {
        let features = matrix(&features, "features")?;
        let time = vector(&time, "time")?;
        let event = vector(&event, "event")?;
        py.detach(|| firthmodels::CoxData::new(features, time, event))
            .map(Self)
            .map_err(to_py_err)
    }

    #[pyo3(signature = (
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
        sample_weight: Option<PyReadonlyArray1<'_, f64>>,
        offset: Option<PyReadonlyArray1<'_, f64>>,
        penalty_weight: f64,
        max_iterations: usize,
        max_step: f64,
        max_half_steps: usize,
        gradient_tolerance: f64,
        step_tolerance: f64,
    ) -> Result<CoxFit, PyErr> {
        let sample_weight = sample_weight
            .as_ref()
            .map(|array| vector(array, "sample_weight"))
            .transpose()?;
        let offset = offset
            .as_ref()
            .map(|array| vector(array, "offset"))
            .transpose()?;
        let options = CoxOptions {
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
            let mut model = data.model().options(options);
            if let Some(sample_weight) = sample_weight {
                model = model.sample_weight(sample_weight);
            }
            if let Some(offset) = offset {
                model = model.offset(offset);
            }
            model.fit()
        })
        .map(CoxFit)
        .map_err(to_py_err)
    }
}

#[pyclass(frozen, module = "firthmodels._core")]
pub struct CoxFit(firthmodels::CoxFit);

#[pymethods]
impl CoxFit {
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.0.coefficients())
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
        let k = self.0.coefficients().len();
        self.0
            .covariance()
            .map(|covariance| PyArray1::from_slice(py, covariance).reshape([k, k]))
            .transpose()
    }

    #[getter]
    fn unique_times<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.0.unique_times())
    }

    #[getter]
    fn cumulative_baseline_hazard<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.0.cumulative_baseline_hazard())
    }

    #[getter]
    fn log_cumulative_baseline_hazard<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.0.log_cumulative_baseline_hazard())
    }

    #[getter]
    fn baseline_survival<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.0.baseline_survival())
    }

    /// Copies the inputs of the fit as `(features, time, event, sample_weight, offset, options)`.
    /// The rows are the stored rows of the crate's `CoxData`. The keys of `options` are the keyword
    /// arguments of `CoxData.fit`.
    fn inputs<'py>(&self, py: Python<'py>) -> Result<CoxInputs<'py>, PyErr> {
        let data = self.0.data();
        let features =
            Array2::from_shape_vec((data.nrows(), data.n_features()), data.features_row_major())
                .expect("the copy has nrows * n_features entries")
                .into_pyarray(py);
        let CoxOptions {
            penalty_weight,
            solver,
        } = self.0.options();
        Ok((
            features,
            PyArray1::from_slice(py, data.time()),
            PyArray1::from_slice(py, data.event()),
            self.0
                .sample_weight()
                .map(|weight| PyArray1::from_slice(py, weight)),
            self.0
                .offset()
                .map(|offset| PyArray1::from_slice(py, offset)),
            options_dict(py, penalty_weight, solver)?,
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

#[pyfunction]
pub fn concordance_index(
    py: Python<'_>,
    time: PyReadonlyArray1<'_, f64>,
    event: PyReadonlyArray1<'_, bool>,
    risk: PyReadonlyArray1<'_, f64>,
) -> Result<f64, PyErr> {
    let time = vector(&time, "time")?;
    let event = vector(&event, "event")?;
    let risk = vector(&risk, "risk")?;
    py.detach(|| firthmodels::concordance_index(time, event, risk))
        .map_err(to_py_err)
}
