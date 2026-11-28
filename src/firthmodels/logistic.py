from collections.abc import Sequence
from typing import Literal, Self, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import expit
from sklearn.base import ClassifierMixin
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
from firthmodels._base import _FirthEstimator
from firthmodels._utils import (
    readable,
    resolve_feature_indices,
    validate_offset,
)


class FirthLogisticRegression(ClassifierMixin, _FirthEstimator):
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
    max_iter : int, default=25
        Maximum number of Newton-Raphson iterations.
    max_step : float, default=5.0
        Maximum step size per coefficient
    max_halfstep : int, default=25
        Maximum number of step-halvings per iteration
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

    def __init__(
        self,
        max_iter: int = 25,
        max_step: float = 5.0,
        max_halfstep: int = 25,
        gtol: float = 1e-4,
        xtol: float = 1e-4,
        fit_intercept: bool = True,
        penalty_weight: float = 0.5,
        n_jobs: int | None = None,
    ) -> None:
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
        options = self._fit_options()
        X, y = self._validate_input(X, y)
        sample_weight = cast(
            NDArray[np.float64],
            _check_sample_weight(
                sample_weight, X, dtype=np.float64, ensure_non_negative=True
            ),
        )
        if offset is not None:
            offset = readable(validate_offset(offset, X.shape[0]))

        fit = self._fit_core(
            X, self.fit_intercept, y, readable(sample_weight), offset, options
        )
        self._store_fit(fit)
        self.intercept_ = fit.intercept
        self._cov = fit.covariance
        return self

    @staticmethod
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

    def _params(self) -> NDArray[np.float64]:
        if self.fit_intercept:
            return np.append(self.coef_, self.intercept_)
        return self.coef_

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
            - str: single feature by name (requires `feature_names_in_`)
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
        return self._conf_int(alpha, method, features, max_iter, tol)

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
        """Validate X and y, and encode y to 0/1."""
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
