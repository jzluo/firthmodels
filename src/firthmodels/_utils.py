from typing import Sequence, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.utils.validation import check_array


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
