"""Run an inspectable version of the channel-design loop.

The original PAL_fluid integration exchanges arrays between long-lived MPI
workers. Here the coordinator runs the swarms and the ensemble. Only label
requests are distributed. A round ends when the selected labels are ready.
"""

import base64
from concurrent.futures import Executor

import numpy as np

from .oracle import synthetic_label
from .pso import Swarm
from .selection import select
from .surrogate import TinyCNN, patch_counts


SHAPE = (32, 128)
INITIAL_SIZE = 24
SWARMS = 2
PARTICLES = 12


def _fit(models, x, y, seed, version):
    for i, model in enumerate(models):
        model.fit(x, y, seed=[seed, 2, version, i])


def _candidates(number, positions, masks, predictions, decision):
    """Preserve the exact inputs of a decision before advancing the PSO."""
    rows = []
    for g, p in np.ndindex(decision.selected.shape):
        reason = "screened"
        if decision.uncertain[g, p]:
            reason = "uncertain"
        elif decision.vip[g, p]:
            reason = "high_ra"
        rows.append({
            "id": f"r{number:02d}-g{g+1:02d}-p{p+1:02d}",
            "generator": g + 1, "particle": p + 1, "reason": reason,
            "score": float(decision.scores[g, p]), "ra": float(decision.ra[g, p]),
            "mean": decision.mean[g, p].tolist(),
            "predictions": predictions[:, g, p].tolist(),
            "parameters": positions[g, p].tolist(),
            "mask": base64.b64encode(np.packbits(masks[g, p]).tobytes()).decode("ascii"),
            "label": None,
        })
    return rows


def run(executor: Executor, *, seed: int = 17, rounds: int = 4) -> dict:
    """Run seeded swarms and train a two-member ensemble using synthetic data."""
    if seed < 0 or not 1 <= rounds <= 30:
        raise ValueError("Provide a nonnegative seed and 1 to 30 rounds.")
    initial = Swarm(INITIAL_SIZE, [seed, 0], SHAPE)
    x = patch_counts(initial.masks)
    y = np.array([synthetic_label(mask) for mask in initial.masks])
    models = [TinyCNN.initialize(y, [seed, 1, i]) for i in range(2)]
    _fit(models, x, y, seed, version=0)
    swarms = [Swarm(PARTICLES, [seed, 3, g], SHAPE) for g in range(SWARMS)]
    history = []
    for i in range(rounds):
        masks = np.stack([s.masks for s in swarms])
        positions = np.stack([s.positions for s in swarms])
        features = patch_counts(masks.reshape(-1, *SHAPE))
        preds = np.stack([model.predict(features) for model in models])
        preds = preds.reshape(len(models), SWARMS, PARTICLES, 2)
        decision = select(preds, updated=(i > 0))
        rows = _candidates(i + 1, positions, masks, preds, decision)

        # Only selected candidates reach the oracle. Workers run independently
        # while the coordinator constructs the next set of valid geometries.
        ids = np.flatnonzero(decision.selected)
        flat = masks.reshape(-1, *SHAPE)
        pending = {j: executor.submit(synthetic_label, flat[j]) for j in ids}
        if i + 1 < rounds:
            for g, swarm in enumerate(swarms):
                swarm.step(decision.feedback[g], decision.selected[g])

        # Associate results by candidate, never by order of completion.
        before = len(y)
        labels = []
        for j, future in pending.items():
            label = future.result()
            rows[j]["label"] = list(label)
            labels.append(label)
        if labels:
            x = np.concatenate([x, features[ids]])
            y = np.vstack([y, labels])
            _fit(models, x, y, seed, version=i + 1)
        history.append({
            "round": i + 1, "model_version": i,
            "train_before": before, "train_after": len(y),
            "thresholds": decision.thresholds.tolist(), "candidates": rows,
        })

    return {"seed": seed, "initial_size": INITIAL_SIZE, "shape": list(SHAPE),
            "oracle": "synthetic", "rounds": history}
