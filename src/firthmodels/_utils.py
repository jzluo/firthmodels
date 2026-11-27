import warnings
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from numbers import Integral
from typing import TypeVar, cast

import numpy as np
from joblib import cpu_count
from numpy.typing import ArrayLike, NDArray
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils.validation import check_array

from firthmodels import _core

T = TypeVar("T")


def readable(a: NDArray[np.float64]) -> NDArray[np.float64]:
    """Copy `a` only when `_core` cannot read it in place."""
    if a.flags.aligned and (a.flags.c_contiguous or a.flags.f_contiguous):
        return a
    return np.array(a, order="C")


def resolve_feature_indices(
    features: int | str | Sequence[int | str] | None,
    *,
    n_params: int,
    feature_names_in: NDArray[np.str_] | None = None,
    intercept_idx: int | None = None,
) -> list[int]:
    """Convert feature names and/or indices to list of parameter indices."""
    if features is None:
        return list(range(n_params))

    features_seq = (
        [features] if isinstance(features, (int, np.integer, str)) else features
    )

    feature_names_map = (
        {name: i for i, name in enumerate(feature_names_in)}
        if feature_names_in is not None
        else None
    )

    indices = []
    for feat in features_seq:
        if isinstance(feat, str):
            if feat == "intercept":
                if intercept_idx is None:
                    raise ValueError("Model has no intercept")
                indices.append(intercept_idx)
            elif feature_names_map is None:
                raise ValueError(
                    "No feature names available. Pass a DataFrame to fit(), or use "
                    "integer indices."
                )
            else:
                try:
                    indices.append(feature_names_map[feat])
                except KeyError:
                    raise KeyError(f"Unknown feature: '{feat}'") from None
        elif isinstance(feat, (int, np.integer)):
            if not 0 <= feat < n_params:
                raise IndexError(f"Feature index out of range: {feat}")
            indices.append(int(feat))
        else:
            raise TypeError(
                f"Elements of `features` must be int or str, got {type(feat)}"
            )
    return indices


def resolve_n_jobs(n_jobs: int | None) -> int:
    """Resolve `n_jobs` to a positive thread count."""
    if n_jobs is None:
        return 1
    if not isinstance(n_jobs, Integral):
        raise TypeError(f"n_jobs must be an integer or None, got {n_jobs!r}.")
    if n_jobs == 0:
        raise ValueError(
            "n_jobs=0 is not supported; pass a positive number of threads, or -1 "
            "for all processors."
        )
    if n_jobs < 0:
        return max(cpu_count() + 1 + n_jobs, 1)
    return n_jobs


def run_tasks(tasks: Sequence[Callable[[], T]], n_threads: int) -> Iterator[T]:
    """Yield the result of each task in order, running up to `n_threads` tasks at once."""
    n_threads = min(n_threads, len(tasks))
    if n_threads <= 1:
        for task in tasks:
            yield task()
        return
    executor = ThreadPoolExecutor(n_threads)
    try:
        futures = [executor.submit(task) for task in tasks]
        for future in futures:
            yield future.result()
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def validate_offset(offset: ArrayLike | None, n_samples: int) -> NDArray[np.float64]:
    """Validate an offset vector, defaulting to zeros."""
    if offset is None:
        return np.zeros(n_samples, dtype=np.float64)

    offset_arr = cast(
        NDArray[np.float64],
        check_array(offset, ensure_2d=False, dtype=np.float64, input_name="offset"),
    )
    if offset_arr.ndim != 1:
        raise ValueError("offset must be a one-dimensional array")
    if offset_arr.shape[0] != n_samples:
        raise ValueError(
            f"Length of offset ({offset_arr.shape[0]}) does not match "
            f"number of samples ({n_samples})"
        )
    return offset_arr


@dataclass(frozen=True)
class LRTResult:
    """Result of a joint likelihood ratio test.

    Attributes
    ----------
    statistic : float
        Chi-squared statistic.
    pvalue : float
        Upper-tail chi-squared p-value.
    df : int
        Degrees of freedom (the number of tested features).
    """

    statistic: float
    pvalue: float
    df: int


def to_lrt_result(result: _core.LrtResult) -> LRTResult:
    """Convert a `_core.LrtResult` into an `LRTResult`, warning if the test is invalid."""
    if result.status != "valid":
        warnings.warn(
            f"Joint LRT was not computed ({result.fit_status or result.status}); "
            "statistic and p-value are NaN.",
            ConvergenceWarning,
            stacklevel=3,  # caller -> joint_lrt() -> to_lrt_result
        )
    return LRTResult(result.chi_squared, result.p_value, result.degrees_of_freedom)
