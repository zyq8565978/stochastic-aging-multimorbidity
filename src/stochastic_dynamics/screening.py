"""Validate the shape and numerical support of the standardized rate arrays."""

import numpy as np
from src.config import BOOTSTRAP_REPS


def check_joint(arrays, cohort):
    """Allow only finite coefficient vectors and their corresponding margins."""
    width = 72 if cohort == "mhas" else 75
    dimensions = {
        "beta": (BOOTSTRAP_REPS, width),
        "beta_point": (width,),
        "margins": (BOOTSTRAP_REPS, 6, 4),
        "margins_point": (6, 4),
    }
    allowed = {
        f"{definition}__{field}": shape
        for definition in ("state", "state_unstrat")
        for field, shape in dimensions.items()
    }
    if set(arrays) != set(allowed):
        raise ValueError("Unexpected standardized model fields")
    for key, shape in allowed.items():
        a = arrays[key]
        if a.shape != shape or a.dtype.kind != "f":
            raise ValueError("Unexpected standardized model dimensions")
        if not np.isfinite(a).all() or np.any(np.abs(a) > 1.0e8):
            raise ValueError("Invalid standardized model coefficients")
