from collections.abc import Sequence
from typing import Literal, TypedDict, final

import numpy as np
from numpy.typing import NDArray

_FitStatus = Literal["converged", "step_halving_failed", "maximum_iterations"]
_InferenceStatus = Literal[
    "valid",
    "full_fit_nonconvergence",
    "constrained_fit_nonconvergence",
    "non_finite_likelihood",
    "profile_bound_nonconvergence",
    "profile_bound_wrong_side",
    "unknown",
]

class _FitOptions(TypedDict):
    penalty_weight: float
    max_iterations: int
    max_step: float
    max_half_steps: int
    gradient_tolerance: float
    step_tolerance: float

_LogisticInputs = tuple[
    NDArray[np.float64],
    bool,
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    _FitOptions,
]
_CoxInputs = tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.bool_],
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    _FitOptions,
]

@final
class LrtResult:
    @property
    def chi_squared(self) -> float: ...
    @property
    def p_value(self) -> float: ...
    @property
    def degrees_of_freedom(self) -> int: ...
    @property
    def status(self) -> _InferenceStatus: ...
    @property
    def fit_status(self) -> _FitStatus | None: ...

@final
class ProfileBound:
    @property
    def bound(self) -> float: ...
    @property
    def status(self) -> _InferenceStatus: ...
    @property
    def iterations(self) -> int: ...

@final
class LogisticData:
    def __init__(self, features: NDArray[np.float64]) -> None: ...
    @staticmethod
    def without_intercept(features: NDArray[np.float64]) -> LogisticData: ...
    def fit(
        self,
        response: NDArray[np.float64],
        sample_weight: NDArray[np.float64] | None,
        offset: NDArray[np.float64] | None,
        *,
        penalty_weight: float,
        max_iterations: int,
        max_step: float,
        max_half_steps: int,
        gradient_tolerance: float,
        step_tolerance: float,
    ) -> LogisticFit: ...

@final
class LogisticFit:
    @property
    def coefficients(self) -> NDArray[np.float64]: ...
    @property
    def intercept(self) -> float: ...
    @property
    def log_likelihood(self) -> float: ...
    @property
    def iterations(self) -> int: ...
    @property
    def status(self) -> _FitStatus: ...
    @property
    def standard_errors(self) -> NDArray[np.float64]: ...
    @property
    def p_values(self) -> NDArray[np.float64]: ...
    @property
    def covariance(self) -> NDArray[np.float64] | None: ...
    def inputs(self) -> _LogisticInputs: ...
    def likelihood_ratio_test(
        self, indices: Sequence[int], *, warm_start: bool
    ) -> LrtResult: ...
    def profile_confidence_bound(
        self,
        index: int,
        tail: Literal["lower", "upper"],
        *,
        alpha: float,
        max_iterations: int,
        tolerance: float,
    ) -> ProfileBound: ...

@final
class CoxData:
    def __init__(
        self,
        features: NDArray[np.float64],
        time: NDArray[np.float64],
        event: NDArray[np.bool_],
    ) -> None: ...
    def fit(
        self,
        sample_weight: NDArray[np.float64] | None,
        offset: NDArray[np.float64] | None,
        *,
        penalty_weight: float,
        max_iterations: int,
        max_step: float,
        max_half_steps: int,
        gradient_tolerance: float,
        step_tolerance: float,
    ) -> CoxFit: ...

@final
class CoxFit:
    @property
    def coefficients(self) -> NDArray[np.float64]: ...
    @property
    def log_likelihood(self) -> float: ...
    @property
    def iterations(self) -> int: ...
    @property
    def status(self) -> _FitStatus: ...
    @property
    def standard_errors(self) -> NDArray[np.float64]: ...
    @property
    def p_values(self) -> NDArray[np.float64]: ...
    @property
    def covariance(self) -> NDArray[np.float64] | None: ...
    @property
    def unique_times(self) -> NDArray[np.float64]: ...
    @property
    def cumulative_baseline_hazard(self) -> NDArray[np.float64]: ...
    @property
    def log_cumulative_baseline_hazard(self) -> NDArray[np.float64]: ...
    @property
    def baseline_survival(self) -> NDArray[np.float64]: ...
    def inputs(self) -> _CoxInputs: ...
    def likelihood_ratio_test(
        self, indices: Sequence[int], *, warm_start: bool
    ) -> LrtResult: ...
    def profile_confidence_bound(
        self,
        index: int,
        tail: Literal["lower", "upper"],
        *,
        alpha: float,
        max_iterations: int,
        tolerance: float,
    ) -> ProfileBound: ...

def concordance_index(
    time: NDArray[np.float64], event: NDArray[np.bool_], risk: NDArray[np.float64]
) -> float: ...
