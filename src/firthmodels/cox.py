from collections.abc import Sequence
from typing import Literal, Self, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.utils.validation import (
    _check_sample_weight,  # pyrefly: ignore[missing-module-attribute]
    check_is_fitted,
    validate_data,  # pyrefly: ignore[missing-module-attribute]
)

from firthmodels import _core
from firthmodels._base import _FirthEstimator
from firthmodels._utils import (
    readable,
    resolve_feature_indices,
    validate_offset,
)


class FirthCoxPH(_FirthEstimator):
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
        options = self._fit_options()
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

        fit = self._fit_core(X, time, event, sample_weight, offset, options)
        self._store_fit(fit)
        self.unique_times_ = fit.unique_times
        self.cum_baseline_hazard_ = fit.cumulative_baseline_hazard
        self.baseline_survival_ = fit.baseline_survival
        self._log_cum_baseline_hazard = fit.log_cumulative_baseline_hazard
        return self

    @staticmethod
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

    def _params(self) -> NDArray[np.float64]:
        return self.coef_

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
            - str: single feature by name (requires `feature_names_in_`)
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
        return self._conf_int(alpha, method, features, max_iter, tol)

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
