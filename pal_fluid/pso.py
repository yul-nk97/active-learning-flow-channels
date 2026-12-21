"""Surrogate-driven particle swarm from the PAL_fluid research workflow.

Adapted from the team's flow_channel/generator.py and PSO/pparameters.py.
The caller controls the iteration loop and model update schedule. This
standalone version has no MPI, file polling, plotting or restart side effects.
"""

from operator import index

import numpy as np

from .geometry import DIM, is_valid, rasterize


_CF_MIN, _CF_MAX = 0.065, 10.0
_MAX_RETRIES = 100


class Swarm:
    """Optimize predicted 2*St/Cf for a population of channel geometries.

    The source uses a unit channel height. Velocities are capped at half
    that height. Positions are constrained by the geometry validity test.
    max_iter sets the annealing horizon, with constant coefficients beyond it.
    """

    def __init__(self, size: int, seed: int, shape=(32, 128), max_iter=200, *, backend="demo"):
        self.size = index(size)
        self.max_iter = index(max_iter)
        if self.size < 1 or self.max_iter < 1:
            raise ValueError("size and max_iter must be positive.")
        self.shape = tuple(shape)
        self.backend = backend
        self.iteration = 0
        self._rng = np.random.default_rng(seed)
        self.positions = self._rng.uniform(-0.5, 0.5, (self.size, DIM))
        self.velocities = self._rng.uniform(-0.1, 0.1, self.positions.shape)
        self.masks = self._refresh_masks()
        self.personal_best = self.positions.copy()
        self.personal_fitness = np.full(self.size, np.inf)

    def _refresh_masks(self):
        """Repair invalid shapes with bounded resampling, even at startup."""
        masks = []
        for i, position in enumerate(self.positions):
            mask = rasterize(position, self.shape, backend=self.backend)
            if not is_valid(mask):
                for _ in range(_MAX_RETRIES):
                    position[:] = self._rng.uniform(-0.5, 0.5, DIM)
                    mask = rasterize(position, self.shape, backend=self.backend)
                    if is_valid(mask):
                        break
                else:
                    position.fill(0.0)
                    mask = rasterize(position, self.shape, backend=self.backend)
                    if not is_valid(mask):
                        raise RuntimeError("The fallback channel failed the geometry checks.")
                if self.iteration:
                    self.velocities[i] = self._rng.uniform(-0.04, 0.04, DIM)
            masks.append(mask)
        return np.stack(masks)

    @property
    def best_position(self):
        """Return a copy of the best admissible design, or None before one exists."""
        i = np.argmin(self.personal_fitness)
        if not np.isfinite(self.personal_fitness[i]):
            return None
        return self.personal_best[i].copy()

    def step(self, predictions, selected):
        """Score the current swarm, then replace positions and masks in place.

        predictions contains one [Cf, St] pair per particle in physical units.
        selected is a boolean vector flagging candidates sent to the oracle.
        They retain any older personal best but cannot set a new one now.
        """
        values = np.asarray(predictions, dtype=float)
        skip = np.asarray(selected)
        if values.shape != (self.size, 2):
            raise ValueError(f"Expected predictions of shape ({self.size}, 2).")
        if skip.shape != (self.size,) or skip.dtype.kind != "b":
            raise ValueError(f"Expected a boolean selection vector of length {self.size}.")

        # Apply the same eligibility rules from iteration zero. Invalid or
        # unscored predictions must never displace a feasible incumbent.
        cf, st = values.T
        eligible = (
            ~skip & np.isfinite(values).all(axis=1)
            & (cf >= _CF_MIN) & (cf <= _CF_MAX) & (st > 0)
        )
        fitness = np.full(self.size, np.inf)
        with np.errstate(over="ignore"):
            fitness[eligible] = -2.0 * st[eligible] / cf[eligible]
        improved = np.isfinite(fitness) & (fitness < self.personal_fitness)
        self.personal_fitness[improved] = fitness[improved]
        self.personal_best[improved] = self.positions[improved]

        # The source schedules both coefficients from 0.75 down to 0.50.
        # One random factor per particle and term is shared across coordinates.
        progress = min(self.iteration / self.max_iter, 1.0)
        inertia = 0.9 - 0.5 * progress
        coefficient = 0.75 - 0.25 * progress
        r1, r2 = self._rng.uniform(0.5, 1.0, (2, self.size, 1))
        known = np.isfinite(self.personal_fitness)
        self.velocities *= inertia
        self.velocities[known] += (
            coefficient * r1[known] * (self.personal_best[known] - self.positions[known])
        )
        best = self.best_position
        if best is not None:
            self.velocities += coefficient * r2 * (best - self.positions)
        np.clip(self.velocities, -0.5, 0.5, out=self.velocities)
        self.positions += self.velocities
        self.iteration += 1
        self.masks = self._refresh_masks()
