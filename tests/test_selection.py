"""Small synthetic ensembles for the PAL_fluid candidate-selection demo."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from pal_fluid.selection import prioritize, select


def ensemble(mean, relative_spread):
    """Two models equally far above and below each specified mean."""
    mean = np.asarray(mean, dtype=float)
    delta = mean * np.asarray(relative_spread)[..., None]
    return np.stack((mean - delta, mean + delta))


class SelectionTests(unittest.TestCase):
    def test_local_quantile_floor_and_cap(self):
        spread = [[0, 0.125, 0.25, 0.5], [0, 0.0625, 0.125, 0.25]]
        predictions = ensemble([1, 0.125], spread)
        result = select(predictions, updated=False, quantile=0.5, floor=0.15625, cap=0)
        assert_allclose(result.scores, spread)
        assert_allclose(result.thresholds, [0.1875, 0.15625])
        assert_array_equal(result.uncertain, [[0, 0, 1, 1], [0, 0, 0, 1]])
        capped = select(predictions, updated=False, quantile=0.5, cap=1)
        assert_array_equal(capped.selected, [[0, 0, 0, 1], [0, 0, 0, 1]])
        self.assertFalse(capped.vip.any())

    def test_vips_are_global_and_overlap_does_not_backfill(self):
        # Both best ratios are in generator 0. The best is already uncertain.
        means = [[[0.25, 0.25], [0.5, 0.25]], [[1, 0.25], [1, 0.125]]]
        predictions = ensemble(means, [[0.5, 0], [0, 0]])
        original = predictions.copy()
        before = select(predictions, updated=False, floor=0.25, top_k=2)
        after = select(predictions, updated=True, floor=0.25, top_k=2)
        assert_array_equal(before.selected, [[1, 0], [0, 0]])
        assert_array_equal(after.uncertain, before.selected)
        assert_array_equal(after.vip, [[0, 1], [0, 0]])
        assert_array_equal(after.selected, [[1, 1], [0, 0]])
        assert_array_equal(after.feedback[0], np.zeros((2, 2)))
        assert_allclose(after.feedback[1], means[1])
        assert_allclose(after.mean, means)
        assert_array_equal(predictions, original)

    def test_disagreement_and_ratio_use_both_models(self):
        predictions = np.array([[[[0.5, 0.125]]], [[[1.5, 0.125]]]])
        result = select(predictions, updated=False)
        assert_allclose(result.scores, [[0.5 / np.sqrt(2)]])
        assert_allclose(result.ra, [[0.25]])

    def test_ra_guards_exclude_invalid_vips(self):
        means = [[[0, 1], [1e-4, 0.1], [1, 0], [0.01, 0.1], [0.0625, 0.3125]]]
        result = select(ensemble(means, 0), updated=True, floor=1, top_k=5)
        assert_allclose(result.ra, [[-1, -1, -1, -1, 10]])
        assert_array_equal(result.vip, [[0, 0, 0, 0, 1]])

    def test_inclusive_threshold_and_stable_ties(self):
        predictions = ensemble([1, 0.125], [[0.25, 0.25, 0.25]])
        result = select(predictions, updated=False, quantile=1, floor=0.25, cap=2)
        assert_array_equal(result.selected, [[1, 1, 0]])

    def test_invalid_selection_inputs(self):
        valid = np.ones((2, 1, 3, 2))
        for bad in (valid[0], valid[:1], valid[..., :1], valid[:, :, :0], valid * np.nan):
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                select(bad, updated=False)
        for options in (dict(quantile=1.1), dict(floor=-1), dict(cap=-1), dict(top_k=0.5)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                select(valid, updated=False, **options)


class QueueTests(unittest.TestCase):
    def test_vip_priority_preserves_queue_order_before_truncation(self):
        means = [[1, 0.25], [1, 0.125], [0.5, 0.25], [1, 0.25], [0.25, 0.25]]
        predictions = ensemble(means, [0.125, 0.5, 0, 0.25, 0])
        assert_array_equal(prioritize(predictions, top_k=2), [2, 4, 1, 3, 0])
        assert_array_equal(prioritize(predictions, top_k=2, limit=3), [2, 4, 1])
        assert_array_equal(prioritize(predictions, top_k=0, limit=2), [1, 3])

    def test_empty_queue_and_zero_limit(self):
        empty = prioritize(np.empty((2, 0, 2)))
        self.assertEqual(empty.shape, (0,))
        self.assertTrue(np.issubdtype(empty.dtype, np.integer))
        self.assertEqual(prioritize(np.ones((2, 3, 2)), limit=0).size, 0)
        with self.assertRaises(ValueError):
            prioritize(np.ones((2, 3, 2)), limit=-1)
