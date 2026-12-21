"""Fast, synthetic oracle for testing the orchestration without OpenFOAM."""

import numpy as np

from .geometry import is_valid


def synthetic_label(mask):
    """Illustrative nonlinear labels from openness and wall variation.

    These coefficients were chosen for the demo. They are not fluid equations
    or empirical correlations and cannot be used to evaluate a real design.
    """
    if not is_valid(mask):
        raise ValueError("Cannot label a blocked or disconnected channel.")
    openness = 1.0 - mask.mean(axis=0)
    variation = np.abs(np.diff(mask.astype(float), axis=1)).sum() / mask.shape[1]
    blockage = 1.0 - openness.mean()
    cf = 0.08 + 0.14 * blockage**2 + 0.04 * (1 - openness.min()) + 0.01 * variation
    st = 0.018 + 0.022 * blockage + 0.010 * np.tanh(3 * variation)
    return float(cf), float(st)
