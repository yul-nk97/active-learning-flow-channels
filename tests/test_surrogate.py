"""Independent checks for the CPU CNN and its gradient."""

import unittest
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from pal_fluid.surrogate import TinyCNN, patch_counts, _forward, _gradient


class SurrogateTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.masks = rng.integers(0, 2, (6, 8, 10))
        self.y = rng.normal(size=(6, 2))
        self.x = patch_counts(self.masks)
        self.net = TinyCNN.initialize(self.y, 3)

    def test_histogram_equals_direct_convolution(self):
        kernel, bias, readout, intercept = self.net.params
        windows = sliding_window_view(self.masks, (3, 3), axis=(1, 2))
        conv = windows.reshape(6, -1, 9) @ kernel + bias
        expected = np.maximum(0, conv).mean(axis=1) @ readout + intercept
        np.testing.assert_allclose(_forward(self.x, self.net.params)[0], expected, atol=1e-12)

    def test_backpropagation_against_finite_differences(self):
        params = self.net.params
        rng = np.random.default_rng(79)
        directions = [rng.normal(size=p.shape) for p in params]

        def loss(h):
            adjusted = [p + h * d for p, d in zip(params, directions)]
            residual = _forward(self.x, adjusted)[0] - self.y
            return np.sum(residual**2) / (2 * len(self.y))

        grads = _gradient(self.x, self.y, params)
        analytical = sum((g * d).sum() for g, d in zip(grads, directions))
        h = 1e-7
        self.assertAlmostEqual((loss(h) - loss(-h)) / (2 * h), analytical, places=6)

    def test_learning_changes_filters(self):
        before = self.net.params[0].copy()
        self.net.fit(self.x, self.y, 2)
        self.assertFalse(np.array_equal(before, self.net.params[0]))
        self.assertTrue(np.isfinite(self.net.predict(self.x)).all())

    def test_invalid_images(self):
        for inputs in [self.masks[0], np.full((2, 4, 5), 0.5), self.masks[:0]]:
            with self.assertRaises(ValueError):
                patch_counts(inputs)
