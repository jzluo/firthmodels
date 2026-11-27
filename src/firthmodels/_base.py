import math
import warnings
from collections.abc import Sequence
from functools import partial
from typing import Any, Literal, Self

import numpy as np
import scipy
from numpy.typing import NDArray
from sklearn.base import BaseEstimator
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils.validation import check_is_fitted

from firthmodels import _core
from firthmodels._utils import LRTResult, resolve_n_jobs, run_tasks, to_lrt_result


class _FirthEstimator(BaseEstimator):
    """
    Shared base class for `FirthLogisticRegression` and `FirthCoxPH`, providing
    parameter validation, fit storage, and inference methods.

    Subclasses build the `_core` fit in `fit()` and pass it to `_store_fit()`.
    """

    max_iter: int
    max_step: float
    max_halfstep: int
    gtol: float
    xtol: float
    penalty_weight: float
    n_jobs: int | None
    # Pickling replaces the fit with its inputs. `_get_core_fit` refits from
    # the inputs when they're needed for inference.
    _core_fit: _core.LogisticFit | _core.CoxFit | tuple[Any, ...]

    @staticmethod
    def _fit_core(*args: Any, **kwargs: Any) -> _core.LogisticFit | _core.CoxFit:
        """Fit the `_core` model from positional arguments matching `inputs()`."""
        raise NotImplementedError

    def _params(self) -> NDArray[np.float64]:
        """Return the fitted parameters in `_core` parameter order."""
        raise NotImplementedError

    def _resolve_feature_indices(
        self,
        features: int | str | Sequence[int | str] | None,
    ) -> list[int]:
        """Convert feature names and/or indices to list of parameter indices."""
        raise NotImplementedError

    def _fit_options(self) -> "_core._FitOptions":
        """Validate estimator parameters and return `_core` fit options."""
        if self.max_iter <= 0:
            raise ValueError(f"max_iter must be positive, got {self.max_iter}")
        if self.max_halfstep < 0:
            raise ValueError(
                f"max_halfstep must be non-negative, got {self.max_halfstep}"
            )
        for name in ("max_step", "gtol", "xtol", "penalty_weight"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be finite and non-negative, got {value}")
        resolve_n_jobs(self.n_jobs)
        return {
            "penalty_weight": self.penalty_weight,
            "max_iterations": self.max_iter,
            "max_step": self.max_step,
            "max_half_steps": self.max_halfstep,
            "gradient_tolerance": self.gtol,
            "step_tolerance": self.xtol,
        }

    def _store_fit(self, fit: _core.LogisticFit | _core.CoxFit) -> None:
        """Store `fit` and shared fitted attributes.

        Warns if the fit did not converge or the Fisher information is not
        positive definite.
        """
        self._core_fit = fit
        if fit.status == "step_halving_failed":
            warnings.warn(
                "Step-halving failed to converge. Standard errors and p-values are NaN.",
                ConvergenceWarning,
                stacklevel=3,
            )
        elif fit.status == "maximum_iterations":
            warnings.warn(
                "Maximum number of iterations reached without convergence. "
                "Standard errors and p-values are NaN.",
                ConvergenceWarning,
                stacklevel=3,
            )

        self.coef_ = fit.coefficients
        self.loglik_ = fit.log_likelihood
        self.n_iter_ = fit.iterations
        self.converged_ = fit.status == "converged"
        self.bse_ = fit.standard_errors
        self.pvalues_ = fit.p_values
        if self.converged_ and fit.covariance is None:
            warnings.warn(
                "Fisher information is not positive definite; "
                "standard errors and p-values cannot be computed.",
                RuntimeWarning,
                stacklevel=3,
            )

        n_params = len(self.bse_)
        self.lrt_pvalues_ = np.full(n_params, np.nan)
        self.lrt_bse_ = np.full(n_params, np.nan)

        # _profile_ci_cache and _profile_ci_computed are keyed by (alpha, tol, max_iter)
        self._profile_ci_cache: dict[tuple[float, float, int], NDArray[np.float64]] = {}
        # tracks completed bound computations; False means never tried or interrupted
        self._profile_ci_computed: dict[
            tuple[float, float, int], NDArray[np.bool_]
        ] = {}

    def __getstate__(self) -> dict[str, Any]:
        state = dict(super().__getstate__())
        # `_core` objects cannot be pickled, so store the fit inputs instead.
        fit = state.get("_core_fit")
        if isinstance(fit, (_core.LogisticFit, _core.CoxFit)):
            state["_core_fit"] = fit.inputs()
        return state

    def _get_core_fit(self) -> _core.LogisticFit | _core.CoxFit:
        fit = self._core_fit
        if isinstance(fit, tuple):
            fit = self._fit_core(*fit)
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
            - str: single feature by name (requires `feature_names_in_`)
            - Sequence[int]: multiple features by index
            - Sequence[str]: multiple features by name
            - None: all features (and the intercept, if the model has one)
        warm_start : bool, default=True
            If True, warm-start constrained fits using the covariance from the full
            model (when available).

        Returns
        -------
        self : object
            Fitted estimator.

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
            params = self._params()
            for idx, result in zip(pending, run_tasks(tasks, n_threads), strict=True):
                if result.status != "valid":
                    warnings.warn(
                        f"LRT for parameter {idx} was not computed "
                        f"({result.fit_status or result.status}); p-value and "
                        "back-corrected standard error remain NaN.",
                        ConvergenceWarning,
                        stacklevel=2,
                    )
                    continue
                chi2 = result.chi_squared
                self.lrt_pvalues_[idx] = result.p_value
                self.lrt_bse_[idx] = (
                    abs(params[idx]) / math.sqrt(chi2) if chi2 > 0 else math.inf
                )
        return self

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
            If a numerical factorization fails during the constrained fit, or the
            design matrix is numerically rank deficient or ill-conditioned.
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

    def _conf_int(
        self,
        alpha: float,
        method: Literal["wald", "pl"],
        features: int | str | Sequence[int | str] | None,
        max_iter: int,
        tol: float,
    ) -> NDArray[np.float64]:
        """Implement `conf_int` for both estimators."""
        check_is_fitted(self)
        n_params = len(self.bse_)

        if method == "wald":
            z = scipy.stats.norm.ppf(1 - alpha / 2)
            beta = self._params()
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
                    stacklevel=3,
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
                            stacklevel=3,
                        )
                    else:
                        warnings.warn(
                            f"Profile-likelihood CI for parameter {idx} ({tail} "
                            f"bound) was not computed ({result.status}).",
                            ConvergenceWarning,
                            stacklevel=3,
                        )
                    # mark AFTER completion (interrupt safety for jupyter people)
                    computed[idx, bound_idx] = True
            return ci

        else:
            raise ValueError(f"method must be 'wald' or 'pl', got '{method}'")
