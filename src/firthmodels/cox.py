import math
import warnings
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, Sequence, cast

try:
    from typing import Self
except ImportError:  # Python < 3.11
    from typing_extensions import Self

import numpy as np
import scipy
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils.validation import (
    _check_sample_weight,  # pyrefly: ignore[missing-module-attribute]
    check_is_fitted,
    validate_data,  # pyrefly: ignore[missing-module-attribute]
)

from firthmodels import _core
from firthmodels._utils import (
    LRTResult,
    readable,
    resolve_feature_indices,
    resolve_n_jobs,
    run_tasks,
    to_lrt_result,
    validate_offset,
)


class FirthCoxPH(BaseEstimator):
    """
    Cox proportional hazards with Firth's bias reduction.

    Parameters
    ----------
    max_iter : int, default=50
        Maximum number of Newton-Raphson iterations.
    max_step : float, default=5.0
        Maximum step size per coefficient.
    max_halfstep : int, default=5
        Maximum number of step-halvings per iteration.
    gtol : float, default=1e-4
        Gradient convergence criteria. Converged when max|gradient| < gtol.
    xtol : float, default=1e-6
        Parameter convergence criteria. Converged when max|delta| < xtol.
    penalty_weight : float, default=0.5
        Weight of the Firth penalty term. The default 0.5 corresponds to the standard
        Firth bias reduction method (Heinze and Schemper, 2001), equivalent to using
        Jeffreys' invariant prior. Set to 0 for unpenalized Cox partial likelihood
        estimation.
    n_jobs : int or None, default=None
        Number of threads for `lrt()` and `conf_int(method='pl')` (unused by
        `fit()`). Uses 1 thread by default; pass -1 to use all processors.
        Memory usage scales with `n_jobs` because each active worker allocates
        buffers proportional to the number of samples and distinct event times.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
        Fitted coefficients.
    loglik_ : float
        Fitted penalized log partial likelihood.
    n_iter_ : int
        Number of iterations run.
    converged_ : bool
        Whether the solver converged within `max_iter`.
    bse_ : ndarray of shape (n_features,)
        Wald standard errors from the inverse Fisher information. NaN if the fit
        did not converge.
    pvalues_ : ndarray of shape (n_features,)
        Wald p-values.
    lrt_pvalues_ : ndarray of shape (n_features,)
        Likelihood ratio test p-values. Computed by `lrt()`. Values are
        NaN until computed or if the constrained fit fails.
    lrt_bse_ : ndarray of shape (n_features,)
        Back-corrected standard errors from LRT. Computed by `lrt()`.
        Values are NaN until computed or if the constrained fit fails.
    unique_times_ : ndarray of shape (n_events,)
        Unique event times in ascending order.
    cum_baseline_hazard_ : ndarray of shape (n_events,)
        Breslow cumulative baseline hazard at each unique event time, for a sample
        whose features and offset are zero.
    baseline_survival_ : ndarray of shape (n_events,)
        Baseline survival function at each unique event time.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit (if X has feature names).

    References
    ----------
    Heinze, G., Schemper, M. (2001). A Solution to the Problem of Monotone
    Likelihood in Cox Regression. Biometrics 57(1):114-119.
    """

    if TYPE_CHECKING:
        # `_core_fit` is the `_core` fit. After unpickling, `_core_fit` is the tuple of
        # inputs of that fit until `_get_core_fit` refits.
        _core_fit: _core.CoxFit | _core._CoxInputs

    def __init__(
        self,
        max_iter: int = 50,
        max_step: float = 5.0,
        max_halfstep: int = 5,
        gtol: float = 1e-4,
        xtol: float = 1e-6,
        penalty_weight: float = 0.5,
        n_jobs: int | None = None,
    ) -> None:
        self.max_iter = max_iter
        self.max_step = max_step
        self.max_halfstep = max_halfstep
        self.gtol = gtol
        self.xtol = xtol
        self.penalty_weight = penalty_weight
        self.n_jobs = n_jobs

    def __getstate__(self) -> dict[str, Any]:
        state = dict(super().__getstate__())
        # `_core` objects cannot be pickled, so the state holds the inputs of the fit.
        fit = state.get("_core_fit")
        if isinstance(fit, _core.CoxFit):
            state["_core_fit"] = fit.inputs()
        return state

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        sample_weight: ArrayLike | None = None,
        offset: ArrayLike | None = None,
    ) -> Self:
        """
        Fit the Firth-penalized Cox model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Feature matrix.
        y : array-like or tuple
            Survival outcome encoding. Accepts either:
            - a NumPy structured array with one boolean field (event indicator) and
            one float field (time), or
            - a two-tuple `(event, time)` where `event` is a bool array indicating whether
            the event occurred, and `time` is the observed time (event or censoring).
        sample_weight : array-like of shape (n_samples,), default=None
            Nonnegative case weights. An integer weight `m` gives the same fit as `m`
            copies of the sample. If not provided, each sample has unit weight.
        offset : array-like of shape (n_samples,), default=None
            Fixed offset added to the linear predictor. Offsets aren't stored for
            prediction, and need to be passed to the prediction methods if needed.

        Returns
        -------
        self : FirthCoxPH
            Fitted estimator.
        """
        if self.max_iter <= 0:
            raise ValueError(f"max_iter must be positive, got {self.max_iter}")
        if self.max_halfstep < 0:
            raise ValueError(
                f"max_halfstep must be non-negative, got {self.max_halfstep}"
            )
        if self.max_step < 0:
            raise ValueError(f"max_step must be non-negative, got {self.max_step}")
        if self.gtol < 0 or self.xtol < 0:
            raise ValueError("gtol and xtol must be non-negative.")
        if self.penalty_weight < 0 or not math.isfinite(self.penalty_weight):
            raise ValueError(
                f"penalty_weight must be non-negative and finite, "
                f"got {self.penalty_weight}"
            )
        resolve_n_jobs(self.n_jobs)

        X = validate_data(self, X, dtype=np.float64, ensure_min_samples=2)
        X = readable(cast(NDArray[np.float64], X))
        event, time = _validate_survival_y(y, n_samples=X.shape[0])
        if sample_weight is not None:
            sample_weight = readable(
                cast(
                    NDArray[np.float64],
                    _check_sample_weight(
                        sample_weight, X, dtype=np.float64, ensure_non_negative=True
                    ),
                )
            )
        if offset is not None:
            offset = readable(validate_offset(offset, X.shape[0]))

        fit = _fit_core(
            X,
            time,
            event,
            sample_weight,
            offset,
            {
                "penalty_weight": self.penalty_weight,
                "max_iterations": self.max_iter,
                "max_step": self.max_step,
                "max_half_steps": self.max_halfstep,
                "gradient_tolerance": self.gtol,
                "step_tolerance": self.xtol,
            },
        )
        self._core_fit = fit
        if fit.status == "step_halving_failed":
            warnings.warn(
                "Step-halving failed to converge. Standard errors and p-values are NaN.",
                ConvergenceWarning,
                stacklevel=2,
            )
        elif fit.status == "maximum_iterations":
            warnings.warn(
                "Maximum number of iterations reached without convergence. "
                "Standard errors and p-values are NaN.",
                ConvergenceWarning,
                stacklevel=2,
            )

        self.coef_ = fit.coefficients
        self.loglik_ = fit.log_likelihood
        self.n_iter_ = fit.iterations
        self.converged_ = fit.status == "converged"
        self.bse_ = fit.standard_errors
        self.pvalues_ = fit.p_values
        self._cov = fit.covariance
        if self.converged_ and self._cov is None:
            warnings.warn(
                "Fisher information is not positive definite; "
                "standard errors and p-values cannot be computed.",
                RuntimeWarning,
                stacklevel=2,
            )

        self.unique_times_ = fit.unique_times
        self.cum_baseline_hazard_ = fit.cumulative_baseline_hazard
        self.baseline_survival_ = fit.baseline_survival
        self._log_cum_baseline_hazard = fit.log_cumulative_baseline_hazard

        n_params = len(self.coef_)
        self.lrt_pvalues_ = np.full(n_params, np.nan)
        self.lrt_bse_ = np.full(n_params, np.nan)

        # _profile_ci_cache and _profile_ci_computed are keyed by (alpha, tol, max_iter)
        self._profile_ci_cache: dict[tuple[float, float, int], NDArray[np.float64]] = {}
        # tracks completed bound computations; False means never tried or interrupted
        self._profile_ci_computed: dict[
            tuple[float, float, int], NDArray[np.bool_]
        ] = {}
        return self

    def _get_core_fit(self) -> _core.CoxFit:
        fit = self._core_fit
        if not isinstance(fit, _core.CoxFit):
            fit = _fit_core(*fit)
            self._core_fit = fit
        return fit

    def _inference_skip_reason(self) -> str | None:
        if not self.converged_:
            return "the full-model fit did not converge"
        if not math.isfinite(self.loglik_):
            return "the full-model penalized log-likelihood is non-finite"
        return None

    def lrt(
        self,
        features: int | str | Sequence[int | str] | None = None,
        warm_start: bool = True,
    ) -> Self:
        """
        Compute penalized likelihood ratio test p-values.
        Standard errors are also back-corrected using the effect size estimate and the
        LRT p-value, as in regenie. Useful for meta-analysis where studies are weighted
        by 1/SE².

        Tests each feature separately (1 degree of freedom each). Use `joint_lrt()` to
        test multiple features together.

        Parameters
        ----------
        features : int, str, sequence of int, sequence of str, or None, default=None
            Features to test. If None, test all features.
            - int: single feature by index
            - str: single feature by name (requires `feature_names_in`)
            - Sequence[int]: multiple features by index
            - Sequence[str]: multiple features by name
        warm_start : bool, default=True
            If True, warm-start constrained fits using the covariance from the full
            model (when available).

        Returns
        -------
        self : FirthCoxPH
        """
        check_is_fitted(self)
        n_threads = resolve_n_jobs(self.n_jobs)
        indices = self._resolve_feature_indices(features)

        reason = self._inference_skip_reason()
        if indices and reason is not None:
            warnings.warn(
                f"LRT inference was not computed because {reason}.",
                ConvergenceWarning,
                stacklevel=2,
            )
            return self

        pending = [
            idx for idx in dict.fromkeys(indices) if np.isnan(self.lrt_pvalues_[idx])
        ]
        if pending:
            fit = self._get_core_fit()
            tasks = [
                partial(fit.likelihood_ratio_test, [idx], warm_start=warm_start)
                for idx in pending
            ]
            for idx, result in zip(pending, run_tasks(tasks, n_threads), strict=True):
                self._store_lrt(idx, result)
        return self

    def _store_lrt(self, idx: int, result: _core.LrtResult) -> None:
        if result.status != "valid":
            warnings.warn(
                f"LRT for parameter {idx} was not computed "
                f"({result.fit_status or result.status}); p-value and back-corrected "
                "standard error remain NaN.",
                ConvergenceWarning,
                stacklevel=3,  # caller -> lrt() -> _store_lrt
            )
            return

        chi2 = result.chi_squared
        self.lrt_pvalues_[idx] = result.p_value
        self.lrt_bse_[idx] = (
            abs(self.coef_[idx]) / math.sqrt(chi2) if chi2 > 0 else math.inf
        )

    def joint_lrt(
        self,
        features: int | str | Sequence[int | str],
        warm_start: bool = True,
    ) -> LRTResult:
        """
        Test whether the coefficients of a set of features are all zero.

        Performs a single penalized likelihood ratio test with one degree of freedom
        per feature, leaving `lrt_pvalues_` and `lrt_bse_` unchanged.

        Parameters
        ----------
        features : int, str, sequence of int, or sequence of str
            Features to test together, by index or by name as in `lrt()`.
        warm_start : bool, default=True
            If True, warm-start the constrained fit using the covariance from the
            full model.

        Returns
        -------
        LRTResult
            Chi-squared statistic, p-value, and degrees of freedom. If the full or
            constrained fit did not converge (or a log-likelihood is non-finite),
            `statistic` and `pvalue` are NaN and a `ConvergenceWarning` is emitted.

        Raises
        ------
        TypeError
            If `features` is None.
        ValueError
            If `features` is empty or repeats a feature.
        numpy.linalg.LinAlgError
            If a numerical factorization fails during the constrained fit.
        """
        check_is_fitted(self)
        if features is None:
            raise TypeError(
                "joint_lrt() does not accept features=None; pass the features to test "
                "together."
            )
        indices = self._resolve_feature_indices(features)
        result = self._get_core_fit().likelihood_ratio_test(
            indices, warm_start=warm_start
        )
        return to_lrt_result(result)

    def _resolve_feature_indices(
        self,
        features: int | str | Sequence[int | str] | None,
    ) -> list[int]:
        """Convert feature names and/or indices to list of parameter indices."""
        return resolve_feature_indices(
            features,
            n_params=len(self.coef_),
            feature_names_in=getattr(self, "feature_names_in_", None),
        )

    def conf_int(
        self,
        alpha: float = 0.05,
        method: Literal["wald", "pl"] = "wald",
        features: int | str | Sequence[int | str] | None = None,
        max_iter: int = 50,
        tol: float = 1e-4,
    ) -> NDArray[np.float64]:
        """
        Compute confidence intervals for the coefficients. If `method='pl'`, profile
        likelihood confidence intervals are computed using the Venzon-Moolgavkar method.

        Parameters
        ----------
        alpha : float, default=0.05
            Significance level (default 0.05 for 95% CI)
        method : {'wald', 'pl'}, default='wald'
            Method to compute confidence intervals.
            - 'wald': Wald confidence intervals (fast)
            - 'pl': Profile likelihood confidence intervals (more accurate, slower)
        features: int, str, sequence of int, sequence of str, or None, default=None
            Features to compute CIs for (only used for `method='pl'`).
            If None, compute for all features.
            - int: single feature by index
            - str: single feature by name (requires `feature_names_in`)
            - Sequence[int]: multiple features by index
            - Sequence[str]: multiple features by name
        max_iter : int, default=50
            Maximum number of iterations per bound (only used for `method='pl'`)
        tol : float, default=1e-4
            Convergence tolerance (only used for `method='pl'`)

        Returns
        -------
        ndarray, shape(n_features, 2)
            Column 0: lower bounds, Column 1: upper bounds

        Notes
        -----
        Profile-likelihood CIs are superior to Wald CIs when the likelihood is
        asymmetric, which can occur with small samples or separated data.
        For `method='pl'`, results are cached. Subsequent calls with the same `alpha`,
        `tol`, and `max_iter` return cached values without recomputation.
        A bound that cannot be computed is NaN, with a warning.

        References
        ----------
        Venzon, D.J. and Moolgavkar, S.H. (1988). "A Method for Computing
        Profile-Likelihood-Based Confidence Intervals." Applied Statistics,
        37(1), 87-94
        """
        check_is_fitted(self)
        n_params = len(self.bse_)

        if method == "wald":
            z = scipy.stats.norm.ppf(1 - alpha / 2)
            lower = self.coef_ - z * self.bse_
            upper = self.coef_ + z * self.bse_
            return np.column_stack([lower, upper])

        elif method == "pl":
            n_threads = resolve_n_jobs(self.n_jobs)
            # get or create cache for this (alpha, tol, max_iter) combination
            cache_key = (alpha, tol, max_iter)
            if cache_key not in self._profile_ci_cache:
                self._profile_ci_cache[cache_key] = np.full((n_params, 2), np.nan)
                self._profile_ci_computed[cache_key] = np.zeros(
                    (n_params, 2), dtype=bool
                )
            ci = self._profile_ci_cache[cache_key]
            computed = self._profile_ci_computed[cache_key]

            indices = self._resolve_feature_indices(features)
            reason = self._inference_skip_reason()
            if indices and reason is not None:
                warnings.warn(
                    f"Profile-likelihood CIs were not computed because {reason}.",
                    ConvergenceWarning,
                    stacklevel=2,
                )
                return ci

            pending: list[tuple[int, int, Literal["lower", "upper"]]] = [
                (idx, bound_idx, tail)
                for idx in dict.fromkeys(indices)
                for bound_idx, tail in enumerate(("lower", "upper"))
                if not computed[idx, bound_idx]
            ]
            if pending:
                fit = self._get_core_fit()
                tasks = [
                    partial(
                        fit.profile_confidence_bound,
                        idx,
                        tail,
                        alpha=alpha,
                        max_iterations=max_iter,
                        tolerance=tol,
                    )
                    for idx, _, tail in pending
                ]
                for (idx, bound_idx, tail), result in zip(
                    pending, run_tasks(tasks, n_threads), strict=True
                ):
                    if result.status == "valid":
                        ci[idx, bound_idx] = result.bound
                    elif result.status == "profile_bound_nonconvergence":
                        warnings.warn(
                            f"Profile-likelihood CI did not converge for parameter "
                            f"{idx} ({tail} bound) after {result.iterations} "
                            "iterations.",
                            ConvergenceWarning,
                            stacklevel=2,
                        )
                    else:
                        warnings.warn(
                            f"Profile-likelihood CI for parameter {idx} ({tail} "
                            f"bound) was not computed ({result.status}).",
                            ConvergenceWarning,
                            stacklevel=2,
                        )
                    # mark AFTER completion (interrupt safety for jupyter people)
                    computed[idx, bound_idx] = True
            return ci

        else:
            raise ValueError(f"method must be 'wald' or 'pl', got '{method}'")

    def predict(
        self, X: ArrayLike, offset: ArrayLike | None = None
    ) -> NDArray[np.float64]:
        """
        Return the linear predictor ``X @ coef_ + offset``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Feature matrix.
        offset : array-like of shape (n_samples,), default=None
            Fixed offset added to the linear predictor. If not provided, no
            offset is applied.
        """
        check_is_fitted(self)
        X = validate_data(self, X, dtype=np.float64, reset=False)
        X = cast(NDArray[np.float64], X)
        return X @ self.coef_ + validate_offset(offset, X.shape[0])

    def score(
        self, X: ArrayLike, y: ArrayLike, offset: ArrayLike | None = None
    ) -> float:
        """Return the concordance index for the given test data."""
        risk = self.predict(X, offset=offset)
        event, time = _validate_survival_y(y, n_samples=risk.shape[0])
        return _core.concordance_index(time, event, risk)

    def predict_cumulative_hazard_function(
        self, X: ArrayLike, return_array: bool = True, offset: ArrayLike | None = None
    ) -> NDArray[np.float64]:
        """
        Predict cumulative hazard function for each sample.
        Returns array of shape (n_samples, n_event_times) evaluated at `unique_times_`.
        """
        if not return_array:
            raise NotImplementedError(
                "sksurv StepFunction output not supported; use return_array=True"
            )
        logH = self._log_cumulative_hazard(X, offset)
        return np.exp(logH, out=logH)

    def predict_survival_function(
        self, X: ArrayLike, return_array: bool = True, offset: ArrayLike | None = None
    ) -> NDArray[np.float64]:
        """
        Predict survival function for each sample.
        Returns array of shape (n_samples, n_event_times) evaluated at `unique_times_`.
        """
        if not return_array:
            raise NotImplementedError(
                "sksurv StepFunction output not supported; use return_array=True"
            )
        H = self._log_cumulative_hazard(X, offset)
        # overflow in H saturates survival to exactly 0
        with np.errstate(over="ignore"):
            np.exp(H, out=H)
        np.negative(H, out=H)
        return np.exp(H, out=H)

    def _log_cumulative_hazard(
        self, X: ArrayLike, offset: ArrayLike | None
    ) -> NDArray[np.float64]:
        """Log cumulative hazard matrix, shape (n_samples, n_event_times)"""
        return self._log_cum_baseline_hazard + self.predict(X, offset)[:, None]


def _fit_core(
    features: NDArray[np.float64],
    time: NDArray[np.float64],
    event: NDArray[np.bool_],
    sample_weight: NDArray[np.float64] | None,
    offset: NDArray[np.float64] | None,
    options: "_core._FitOptions",
) -> _core.CoxFit:
    data = _core.CoxData(features, time, event)
    return data.fit(sample_weight, offset, **options)


def _validate_survival_y(
    y: ArrayLike, *, n_samples: int
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """
    Validate and extract survival outcomes.

    Parameters
    ----------
    y : array-like or tuple
        Survival outcome encoding. Accepts either:
        - a NumPy structured array with one boolean field (event indicator) and
          one float field (time), or
        - a two-tuple `(event, time)` where `event` is a bool array indicating whether
          the event occurred, and `time` is the observed time (event or censoring).
    n_samples : int
        Expected number of samples.

    Returns
    -------
    event : ndarray, shape (n_samples,), dtype=bool
        Boolean array where `True` indicates an event.
    time : ndarray, shape (n_samples,), dtype=float64
        Observed times.
    """
    if isinstance(y, np.ndarray) and y.dtype.names is not None:
        names = y.dtype.names
        if len(names) != 2:
            raise ValueError(f"Structured y must have 2 fields, got {len(names)}")

        # Find which field is bool (event) and which is float (time)
        event_field = time_field = None
        for name in names:
            dtype = y.dtype[name]
            if np.issubdtype(dtype, np.bool_):
                event_field = name
            elif np.issubdtype(dtype, np.floating):
                time_field = name

        if event_field is None or time_field is None:
            raise ValueError(
                "Structured y must have one bool field (event) and one float field (time)"
            )
        event = np.asarray(y[event_field])
        time = np.asarray(y[time_field])
    elif isinstance(y, (tuple, list)) and len(y) == 2:
        event, time = np.asarray(y[0]), np.asarray(y[1])
    else:
        raise ValueError(
            "y must be a structured array with fields ('event', 'time') or an "
            "(event, time) tuple."
        )

    if event.ndim != 1 or time.ndim != 1:
        raise ValueError("event and time must be 1-dimensional.")
    if event.shape[0] != time.shape[0]:
        raise ValueError(
            f"event and time must have same length, "
            f"got event: {event.shape[0]} and time: {time.shape[0]}."
        )
    if event.shape[0] != n_samples:
        raise ValueError(f"y has {event.shape[0]} samples, expected {n_samples}.")

    if not np.all((event == 0) | (event == 1)):
        raise ValueError("event must contain only 0/1 or boolean values.")
    event = event.astype(bool)

    time = time.astype(np.float64)
    if not np.all(np.isfinite(time)):
        raise ValueError("time must be finite.")
    if np.any(time < 0):
        raise ValueError("time must be non-negative.")
    if not event.any():
        raise ValueError("At least one event is required to fit a Cox model.")

    return event, time
