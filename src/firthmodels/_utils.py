import math
from dataclasses import dataclass
from typing import Literal, Protocol, Sequence

import numpy as np
from numpy.typing import NDArray


@dataclass
class FirthResult:
    """Output from Firth-penalized optimization"""

    beta: NDArray[np.float64]  # (n_features,) fitted coefficients
    loglik: float  # fitted log-likelihood
    fisher_info: NDArray[
        np.float64
    ]  # (n_features, n_features) Fisher information matrix
    n_iter: int  # number of iterations
    converged: bool  # whether optimization converged
    failure_reason: Literal["step_halving", "max_iter"] | None = None


class IterationQuantities(Protocol):
    """Quantities computed at each iteration of optimization"""

    loglik: float
    modified_score: NDArray[np.float64]
    fisher_info: NDArray[np.float64]


def compensated_sum(terms: NDArray[np.float64]) -> float:
    """math.fsum over 64-term block sums."""
    return math.fsum(np.add.reduceat(terms, np.arange(0, terms.shape[0], 64)))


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
