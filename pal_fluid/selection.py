"""Choose CFD candidates from an ensemble of (Cf, St) predictions.

Adapted from the PAL_fluid research team's flow_channel/utils.py, specifically
prediction_check and adjust_input_for_oracle. The research score helper was
absent from the source snapshot. The relative disagreement and select defaults
below are demonstration choices, not a reconstruction of its numerical scores.

This version uses arrays in place of flattened MPI messages, takes an explicit
weight-update signal, and returns masks or indices without modifying the inputs.
It rejects nonfinite predictions and resolves ties in input order.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Selection:
    """One exchange step. The uncertainty and VIP masks are disjoint.

    Masks, scores and RA have shape (generators, particles). Mean and feedback
    add the final (Cf, St) axis. Each generator has one threshold.
    """

    selected: np.ndarray
    uncertain: np.ndarray
    vip: np.ndarray
    scores: np.ndarray
    ra: np.ndarray
    mean: np.ndarray
    feedback: np.ndarray
    thresholds: np.ndarray


def _check_count(name: str, value: int) -> None:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _statistics(predictions, dimensions: int):
    """Return the ensemble mean, demo disagreement and guarded RA.

    For each output divide the population standard deviation by the absolute
    mean, floored at 1e-12. Take the root mean square of the two ratios so the
    larger numerical scale of Cf does not dominate St. This measures relative
    disagreement, not a calibrated error probability.
    """
    values = np.asarray(predictions, dtype=np.float64)
    if values.ndim != dimensions or values.shape[-1] != 2:
        shape = "(models, generators, particles, 2)" if dimensions == 4 else "(models, candidates, 2)"
        raise ValueError(f"expected predictions of shape {shape}")
    if values.shape[0] < 2:
        raise ValueError("disagreement requires at least two models")
    if not np.isfinite(values).all():
        raise ValueError("predictions must be finite")

    mean = values.mean(axis=0)
    relative = values.std(axis=0) / np.maximum(np.abs(mean), 1e-12)
    scores = np.sqrt(np.mean(relative ** 2, axis=-1))

    # Rank by the ratio of ensemble means, not the mean of individual ratios.
    cf, st = mean[..., 0], mean[..., 1]
    ra = np.full(cf.shape, -1.0)
    np.divide(2 * st, cf, out=ra, where=(cf > 1e-4) & (st > 0))
    ra[ra > 10] = -1.0
    return mean, scores, ra


def _top_ra(ra: np.ndarray, top_k: int) -> np.ndarray:
    """Find up to top_k valid VIPs across all candidates, preserving shape."""
    mask = np.zeros(ra.size, dtype=bool)
    if top_k:
        flat = ra.ravel()
        valid = np.flatnonzero(flat > 0)
        order = np.argsort(-flat[valid], kind="stable")
        mask[valid[order[:top_k]]] = True
    return mask.reshape(ra.shape)


def select(
    predictions, *, updated: bool, quantile=0.8, floor=0.0, cap=3, top_k=2
) -> Selection:
    """Screen predictions of shape (models, generators, particles, 2).

    Each generator submits scores at or above both the quantile and the floor.
    A positive cap limits these proposals per generator. Zero means no cap.
    After a weight update, also consider the top_k valid RA values globally.
    A VIP already selected for uncertainty consumes one of those top_k slots
    and is counted once, under uncertainty. No lower-ranked VIP replaces it.

    Selected feedback pairs are zeroed as the PSO skip signal. RA = -1 flags
    an invalid VIP candidate, which can still be selected for uncertainty.
    """
    _check_count("cap", cap)
    _check_count("top_k", top_k)
    if not 0 <= quantile <= 1:
        raise ValueError("quantile must be between 0 and 1")
    if not np.isfinite(floor) or floor < 0:
        raise ValueError("floor must be finite and nonnegative")

    mean, scores, ra = _statistics(predictions, 4)
    if not scores.size:
        raise ValueError("at least one generator and particle are required")
    thresholds = np.maximum(floor, np.quantile(scores, quantile, axis=1))
    uncertain = scores >= thresholds[:, None]
    if cap:
        for row, row_scores in zip(uncertain, scores):
            if row.sum() > cap:
                order = np.argsort(-row_scores, kind="stable")
                row[order[cap:]] = False

    vip = _top_ra(ra, top_k) & ~uncertain if updated else np.zeros_like(uncertain)
    selected = uncertain | vip
    feedback = mean.copy()
    feedback[selected] = 0.0
    return Selection(selected, uncertain, vip, scores, ra, mean, feedback, thresholds)


def prioritize(predictions, *, limit=1500, top_k=10) -> np.ndarray:
    """Reorder a pending queue from predictions of shape (models, candidates, 2).

    Return at most limit original row indices. As in the research queue, the
    highest-RA candidates share first priority in queue order. The rest follow
    in descending disagreement order. An empty queue returns empty indices.
    """
    _check_count("limit", limit)
    _check_count("top_k", top_k)
    _, scores, ra = _statistics(predictions, 3)
    scores[_top_ra(ra, top_k)] = np.inf
    return np.argsort(-scores, kind="stable")[:limit]
