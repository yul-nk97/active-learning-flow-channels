"""Geometry invariants and PSO update rules for the offline demo."""

import unittest
from unittest.mock import patch

import numpy as np

from pal_fluid.geometry import DIM, is_valid, rasterize
from pal_fluid.pso import Swarm


class GeometryTests(unittest.TestCase):
    def test_grid_convention_and_periodic_seam(self):
        parameters = np.linspace(-0.25, 0.25, DIM)
        mask = rasterize(parameters, shape=(128, 512))
        self.assertEqual(mask.shape, (128, 512))
        self.assertEqual(mask.dtype, np.uint8)
        np.testing.assert_array_equal(np.unique(mask), [0, 1])
        self.assertTrue(mask[[0, -1]].all())
        np.testing.assert_array_equal(mask[:, 0], mask[:, -1])

    def test_flat_and_closed_channels(self):
        flat = rasterize(np.zeros(DIM))
        self.assertEqual(flat.shape, (32, 128))
        self.assertTrue(is_valid(flat))
        self.assertFalse(is_valid(rasterize(np.ones(DIM))))

    def test_connectivity_and_exact_blockage_limit(self):
        mask = np.ones((10, 8), dtype=np.uint8)
        mask[4] = 0
        self.assertTrue(is_valid(mask))  # Exactly 90% solid in every column.
        mask[6, 3] = 0
        self.assertFalse(is_valid(mask))  # An isolated fluid pocket.
        mask[6, 3] = 1
        mask[4, 0] = 1
        self.assertFalse(is_valid(mask))  # Still connected, but blocked at x=0.

    def test_bad_inputs(self):
        for bad in (np.zeros(DIM + 1), np.full(DIM, np.nan), np.zeros((4, 3))):
            with self.assertRaises(ValueError):
                rasterize(bad)
        with self.assertRaises(ValueError):
            rasterize(np.zeros(DIM), backend="unknown")
        with self.assertRaises(ValueError):
            rasterize(np.zeros(DIM), shape=(2, 8))
        self.assertFalse(is_valid(np.full((4, 5), 2)))
        self.assertFalse(is_valid(np.empty((0, 8))))


class SwarmTests(unittest.TestCase):
    def test_only_admissible_predictions_compete(self):
        swarm = Swarm(8, seed=7)
        original = swarm.positions.copy()
        predictions = np.array([
            [0.1, 0.20],   # Highest admissible ratio, but sent to CFD.
            [0.01, 0.15],  # Below the lower Cf limit.
            [11, 55],      # Above the upper Cf limit.
            [0.1, np.inf],
            [np.nan, 0.1],
            [0.1, -0.1],
            [0.065, 0.065],
            [10, 0.1],
        ])
        swarm.step(predictions, np.arange(8) == 0)
        np.testing.assert_array_equal(swarm.best_position, original[6])
        np.testing.assert_allclose(swarm.personal_fitness, [np.inf] * 6 + [-2.0, -0.02])
        swarm.step(np.ones((8, 2)), np.ones(8, dtype=bool))
        np.testing.assert_array_equal(swarm.best_position, original[6])

    def test_missing_best_uses_inertia_only(self):
        swarm = Swarm(1, seed=6)
        swarm.positions.fill(0)
        swarm.velocities.fill(0.01)
        swarm.step([[0.08, 0.04]], [True])
        self.assertIsNone(swarm.best_position)
        np.testing.assert_allclose(swarm.positions, 0.009)

    def test_seeded_runs_and_geometry_consistency(self):
        left, right = (Swarm(12, seed=47, max_iter=2) for _ in range(2))
        for _ in range(4):
            self.assertEqual(left.positions.shape, (12, DIM))
            self.assertEqual(left.masks.shape, (12, 32, 128))
            for position, mask in zip(left.positions, left.masks):
                self.assertTrue(is_valid(mask))
                np.testing.assert_array_equal(mask, rasterize(position))
            for swarm in (left, right):
                swarm.step(np.tile([0.1, 0.02], (12, 1)), np.arange(12) < 3)
            np.testing.assert_array_equal(left.positions, right.positions)
            self.assertLessEqual(np.abs(left.velocities).max(), 0.5)

    def test_bounded_repair_falls_back_to_flat_channel(self):
        def only_flat(parameters, shape, *, backend):
            if np.any(parameters):
                return np.ones(shape, dtype=np.uint8)
            return rasterize(parameters, shape, backend=backend)

        with patch("pal_fluid.pso.rasterize", side_effect=only_flat):
            swarm = Swarm(1, seed=1)
            np.testing.assert_array_equal(swarm.positions, np.zeros((1, DIM)))
            self.assertTrue(is_valid(swarm.masks[0]))

    def test_invalid_shapes_and_non_boolean_selection_are_rejected(self):
        swarm = Swarm(2, seed=4)
        with self.assertRaises(ValueError):
            swarm.step(np.ones((2, 3)), [False, True])
        with self.assertRaises(ValueError):
            swarm.step(np.ones((2, 2)), [0, 1])
        self.assertEqual(swarm.iteration, 0)


if __name__ == "__main__":
    unittest.main()
