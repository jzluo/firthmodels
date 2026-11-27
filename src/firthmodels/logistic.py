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
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score
from sklearn.utils._tags import (
    ClassifierTags,  # pyrefly: ignore[missing-module-attribute]
    Tags,  # pyrefly: ignore[missing-module-attribute]
)
from sklearn.utils.multiclass import type_of_target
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


class FirthLogisticRegression(ClassifierMixin, BaseEstimator):
    """
    Logistic regression with Firth's bias reduction method.

    This estimator fits a logistic regression model with Firth's bias-reduction
    penalty, which helps to mitigate small-sample bias and the problems caused
    by (quasi-)complete separation. In such cases, standard maximum-likelihood
    logistic regression can produce infinite (or extremely large) coefficient
    estimates, whereas Firth logistic regression yields finite, well-behaved
    estimates.

    Parameters
    ----------
    solver : {'newton-raphson'}, default='newton-raphson'
        Optimization algorithm. Only 'newton-raphson' is currently supported.
    max_iter : int, default=25
        Maximum number of iterations
    max_step : float, default=5.0
        Maximum step size per coefficient (Newton-Raphson only)
    max_halfstep : int, default=25
        Maximum number of step-halvings per iteration (Newton-Raphson only)
    gtol : float, default=1e-4
        Gradient convergence criteria. Converged when max|gradient| < gtol.
    xtol : float, default=1e-4
        Parameter convergence criteria. Converged when max|delta| < xtol.
    fit_intercept : bool, default=True
        Whether to fit intercept
    penalty_weight : float, default=0.5
        Weight of the Firth penalty term. The default 0.5 corresponds to the standard
        Firth bias reduction method (Firth, 1993), equivalent to using Jeffreys'
        invariant prior. Set to 0 for unpenalized maximum likelihood estimation.
    n_jobs : int or None, default=None
        Number of threads for `lrt()` and `conf_int(method='pl')` (unused by
        `fit()`). Uses 1 thread by default; pass -1 to use all processors.
        Memory usage scales with `n_jobs` because each active worker allocates
        per-sample working buffers.

    Attributes
    ----------
    classes_ : ndarray of shape (2,)
        A list of the class labels.
    coef_ : ndarray of shape (n_features,)
        The coefficients of the features.
    intercept_ : float
        Fitted intercept. Set to 0.0 if `fit_intercept=False`.
    loglik_ : float
        Fitted penalized log-likelihood.
    n_iter_ : int
        Number of iterations the solver ran.
    converged_ : bool
        Whether the solver converged within `max_iter`.
    bse_ : ndarray of shape (n_params,)
        Wald standard errors from the inverse Fisher information. NaN if the fit
        did not converge. Includes intercept as last element if
        `fit_intercept=True`, where n_params = n_features + 1.
    pvalues_ : ndarray of shape (n_params,)
        Wald p-values. Includes intercept as last element if `fit_intercept=True`.
    lrt_pvalues_ : ndarray of shape (n_params,)
        Likelihood ratio test p-values. Computed by `lrt()`. Values are
        NaN until computed or if the constrained fit fails. Includes intercept as
        last element if `fit_intercept=True`.
    lrt_bse_ : ndarray of shape (n_params,)
        Back-corrected standard errors from LRT. Computed by `lrt()`.
        Values are NaN until computed or if the constrained fit fails. Includes
        intercept as last element if `fit_intercept=True`.
    n_features_in_ : int
        Number of features seen during `fit`.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during `fit`. Defined only when X has feature names
        that are all strings.

    References
    ----------
    Firth D (1993). Bias reduction of maximum likelihood estimates.
    Biometrika 80, 27-38.

    Heinze G, Schemper M (2002). A solution to the problem of separation in logistic
    regression. Statistics in Medicine 21: 2409-2419.

    Mbatchou J et al. (2021). Computationally efficient whole-genome regression for
    quantitative and binary traits. Nature Genetics 53, 1097-1103.

    Examples
    --------
    >>> import numpy as np
    >>> from firthmodels import FirthLogisticRegression
    >>> # x=1 perfectly predicts y=1 (separated data)
    >>> X = np.array([[0], [0], [0], [1], [1], [1]])
    >>> y = np.array([0, 0, 0, 1, 1, 1])
    >>> model = FirthLogisticRegression().fit(X, y)
    >>> model.coef_
    array([3.89181893])
    """

    if TYPE_CHECKING:
        # Pickling replaces the fit with its inputs. `_get_core_fit` refits from
        # the inputs when they're needed for inference.
        _core_fit: _core.LogisticFit | _core._LogisticInputs

    def __init__(
        self,
        solver: Literal["newton-raphson"] = "newton-raphson",
        max_iter: int = 25,
        max_step: float = 5.0,
        max_halfstep: int = 25,
        gtol: float = 1e-4,
        xtol: float = 1e-4,
        fit_intercept: bool = True,
        penalty_weight: float = 0.5,
        n_jobs: int | None = None,
    ) -> None:
        self.solver = solver
        self.max_iter = max_iter
        self.max_step = max_step
        self.max_halfstep = max_halfstep
        self.gtol = gtol
        self.xtol = xtol
        self.fit_intercept = fit_intercept
        self.penalty_weight = penalty_weight
        self.n_jobs = n_jobs

    def __sklearn_tags__(self) -> Tags:
        tags = super().__sklearn_tags__()  # pyrefly: ignore[missing-attribute]
        tags.classifier_tags = ClassifierTags()
        tags.classifier_tags.multi_class = False
        return tags

    def __getstate__(self) -> dict[str, Any]:
        state = dict(super().__getstate__())
        # `_core` objects cannot be pickled, the inputs are stored in the state.
        fit = state.get("_core_fit")
        if isinstance(fit, _core.LogisticFit):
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
        Fit the Firth logistic regression model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Feature matrix.
        y : array-like of shape (n_samples,)
            Target labels.
        sample_weight : array-like of shape (n_samples,), default=None
            Array of weights that are assigned to individual samples. If not provided,
            then each sample is given unit weight.
        offset : array-like of shape (n_samples,), default=None
            Fixed offset added to linear predictor. Offsets aren't stored for
            prediction, and need to be passed to the prediction methods if needed.


        Returns
        -------
        self : FirthLogisticRegression
            Fitted estimator.
        """
        X, y = self._validate_input(X, y)
        sample_weight = cast(
            NDArray[np.float64],
            _check_sample_weight(
                sample_weight, X, dtype=np.float64, ensure_non_negative=True
            ),
        )
        if not np.any(sample_weight[y == 0] > 0) or not np.any(
            sample_weight[y == 1] > 0
        ):
            raise ValueError("Need at least one positive-weight sample in each class.")
        if offset is not None:
            offset = readable(validate_offset(offset, X.shape[0]))

        n_params = X.shape[1] + int(self.fit_intercept)
        n_eff = np.count_nonzero(sample_weight > 0)
        if n_params > n_eff:
            raise ValueError(
                f"Number of parameters ({n_params}) exceeds the effective sample size "
                f"({n_eff})."
            )

        fit = _fit_core(
            X,
            self.fit_intercept,
            y,
            readable(sample_weight),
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
        self.intercept_ = fit.intercept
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

        self.lrt_pvalues_ = np.full(n_params, np.nan)
        self.lrt_bse_ = np.full(n_params, np.nan)

        # _profile_ci_cache and _profile_ci_computed are keyed by (alpha, tol, max_iter)
        self._profile_ci_cache: dict[tuple[float, float, int], NDArray[np.float64]] = {}
        # tracks completed bound computations; False means never tried or interrupted
        self._profile_ci_computed: dict[
            tuple[float, float, int], NDArray[np.bool_]
        ] = {}
        return self

    def _get_core_fit(self) -> _core.LogisticFit:
        fit = self._core_fit
        if not isinstance(fit, _core.LogisticFit):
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
            - None: all features (including intercept if `fit_intercept=True`)
        warm_start : bool, default=True
            If True, warm-start constrained fits using the covariance from the full
            model (when available).

        Returns
        -------
        self : FirthLogisticRegression

        Examples
        --------
        >>> model.fit(X, y).lrt()  # compute LR for all features
        >>> model.lrt_pvalues_
        array([0.00020841, 0.00931731, 0.02363857, 0.0055888 ])
        >>> model.lrt_bse_
        array([0.98628022, 0.25997282, 0.38149783, 0.12218733])
        >>> model.fit(X, y).lrt(0)
        >>> model.lrt_pvalues_
        array([0.00020841,        nan,        nan,        nan])
        >>> model.fit(X, y).lrt(['snp', 'age'])  # by name (requires DataFrame input)
        >>> model.lrt_pvalues_
        array([0.00020841,        nan, 0.02363857,        nan])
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

        beta = self.coef_[idx] if idx < len(self.coef_) else self.intercept_
        chi2 = result.chi_squared
        self.lrt_pvalues_[idx] = result.p_value
        self.lrt_bse_[idx] = abs(beta) / math.sqrt(chi2) if chi2 > 0 else math.inf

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
            If the design matrix is numerically rank deficient or ill-conditioned
            during the constrained fit.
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

    def conf_int(
        self,
        alpha: float = 0.05,
        method: Literal["wald", "pl"] = "wald",
        features: int | str | Sequence[int | str] | None = None,
        max_iter: int = 25,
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
            - None: all features (including intercept if `fit_intercept=True`)
        max_iter : int, default=25
            Maximum number of iterations per bound (only used for `method='pl'`)
        tol : float, default=1e-4
            Convergence tolerance (only used for `method='pl'`)

        Returns
        -------
        ndarray, shape(n_features, 2)
            Column 0: lower bounds, Column 1: upper bounds
            Includes intercept as last row if `fit_intercept=True`.

        Notes
        -----
        Profile-likelihood CIs are superior to Wald CIs when the likelihood is
        asymmetric, which can occur with small samples or separated data.
        For `method='pl'`, results are cached. Subsequent calls with the same `alpha`,
        `tol`, and `max_iter` return cached values without recomputation.
        A bound that cannot be computed is returned as NaN along with a warning.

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
            if self.fit_intercept:
                beta = np.concatenate([self.coef_, [self.intercept_]])
            else:
                beta = self.coef_
            lower = beta - z * self.bse_
            upper = beta + z * self.bse_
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

    def _resolve_feature_indices(
        self,
        features: int | str | Sequence[int | str] | None,
    ) -> list[int]:
        """Convert feature names and/or indices to list of parameter indices."""
        n_coefs = len(self.coef_)
        n_params = n_coefs + 1 if self.fit_intercept else n_coefs

        return resolve_feature_indices(
            features,
            n_params=n_params,
            feature_names_in=getattr(self, "feature_names_in_", None),
            intercept_idx=n_coefs if self.fit_intercept else None,
        )

    def decision_function(
        self,
        X: ArrayLike,
        offset: ArrayLike | None = None,
    ) -> NDArray[np.float64]:
        """
        Return the linear predictor.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Feature matrix.
        offset : array-like of shape (n_samples,), default=None
            Fixed offset added to the linear predictor. If not provided, no
            offset is applied.

        Returns
        -------
        ndarray of shape (n_samples,)
            Linear predictor ``X @ coef_ + intercept_ + offset``.
        """
        check_is_fitted(self)
        X = validate_data(self, X, dtype=np.float64, reset=False)
        X = cast(NDArray[np.float64], X)
        offset_arr = validate_offset(offset, X.shape[0])
        return X @ self.coef_ + self.intercept_ + offset_arr

    def predict_proba(
        self,
        X: ArrayLike,
        offset: ArrayLike | None = None,
    ) -> NDArray[np.float64]:
        """
        Return class probabilities.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Feature matrix.
        offset : array-like of shape (n_samples,), default=None
            Fixed offset added to the linear predictor. If not provided, no
            offset is applied.

        Returns
        -------
        ndarray of shape (n_samples, 2)
            Probability estimates for the two classes.
        """
        scores = self.decision_function(X, offset=offset)
        p1 = expit(scores)
        return np.column_stack([1 - p1, p1])

    def predict(
        self,
        X: ArrayLike,
        offset: ArrayLike | None = None,
    ) -> NDArray[np.int_]:
        """
        Return predicted class labels.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Feature matrix.
        offset : array-like of shape (n_samples,), default=None
            Fixed offset added to the linear predictor. If not provided, no
            offset is applied.

        Returns
        -------
        ndarray of shape (n_samples,)
            Predicted class labels.
        """
        proba = self.predict_proba(X, offset=offset)
        return self.classes_[np.argmax(proba, axis=1)]

    def predict_log_proba(
        self,
        X: ArrayLike,
        offset: ArrayLike | None = None,
    ) -> NDArray[np.float64]:
        """
        Return log class probabilities.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Feature matrix.
        offset : array-like of shape (n_samples,), default=None
            Fixed offset added to the linear predictor. If not provided, no
            offset is applied.

        Returns
        -------
        ndarray of shape (n_samples, 2)
            Log probability estimates for the two classes.
        """
        return np.log(self.predict_proba(X, offset=offset))

    def score(
        self,
        X: ArrayLike,
        y: ArrayLike,
        sample_weight: ArrayLike | None = None,
        offset: ArrayLike | None = None,
    ) -> float:
        """
        Return the mean accuracy on the given test data and labels.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples.
        y : array-like of shape (n_samples,)
            True labels for ``X``.
        sample_weight : array-like of shape (n_samples,), default=None
            Sample weights.
        offset : array-like of shape (n_samples,), default=None
            Fixed offset added to the linear predictor. If not provided, no
            offset is applied.

        Returns
        -------
        float
            Mean accuracy of the predictions.
        """
        return float(
            accuracy_score(
                y,
                self.predict(X, offset=offset),
                sample_weight=sample_weight,
            )
        )

    def _validate_input(
        self, X: ArrayLike, y: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Validate parameters and inputs, encode y to 0/1"""
        if self.solver != "newton-raphson":
            raise ValueError(
                f"solver='{self.solver}' is not supported. "
                "Only 'newton-raphson' is currently implemented."
            )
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
                f"penalty_weight must be non-negative and finite, got {self.penalty_weight}"
            )
        resolve_n_jobs(self.n_jobs)
        X, y = validate_data(
            self,
            X,
            y,
            dtype=np.float64,
            y_numeric=False,
            ensure_min_samples=2,
        )
        X = readable(X)

        y_type = type_of_target(y)
        if y_type == "continuous":
            raise ValueError(
                "Unknown label type: continuous. Only binary classification is supported."
            )

        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError(
                f"Got {len(self.classes_)} classes. Only binary classification is supported."
            )

        # encode y to 0/1
        y = (y == self.classes_[1]).astype(np.float64)

        return X, y


def _fit_core(
    features: NDArray[np.float64],
    has_intercept: bool,
    response: NDArray[np.float64],
    sample_weight: NDArray[np.float64],
    offset: NDArray[np.float64] | None,
    options: "_core._FitOptions",
) -> _core.LogisticFit:
    if has_intercept:
        data = _core.LogisticData(features)
    else:
        data = _core.LogisticData.without_intercept(features)
    return data.fit(response, sample_weight, offset, **options)
