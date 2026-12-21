"""A small trainable CNN for the CPU demonstration.

This model is built for the example. It does not load or reproduce the original
GPU models. The reduction below is exact for a binary image, a single 3x3
convolution, a pointwise nonlinearity and global average pooling. Each 3x3
patch has one of just 512 possible values. Count those patches once, then
train the filters using only the counts. Spatial order beyond a patch is lost.
"""

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


_BITS = 1 << np.arange(9)
_PATCHES = ((np.arange(512)[:, None] & _BITS) > 0).astype(float)


def patch_counts(masks: np.ndarray) -> np.ndarray:
    """Relative frequencies of all valid 3x3 patches in each binary mask."""
    masks = np.asarray(masks)
    if masks.ndim != 3 or len(masks) == 0 or min(masks.shape[1:]) < 3:
        raise ValueError("Provide a nonempty batch of masks with at least 3 rows and columns.")
    if not ((masks == 0) | (masks == 1)).all():
        raise ValueError("Only binary masks can be encoded.")
    patches = sliding_window_view(masks.astype(np.int64), (3, 3), axis=(1, 2))
    codes = np.einsum("nhwij,ij->nhw", patches, _BITS.reshape(3, 3))
    return np.stack([np.bincount(image.ravel(), minlength=512) for image in codes]) / codes[0].size


def _forward(counts, params):
    filters, bias, readout, intercept = params
    responses = np.maximum(0.0, _PATCHES @ filters + bias)
    pooled = counts @ responses
    return pooled @ readout + intercept, responses, pooled


def _gradient(counts, targets, params):
    """Gradient of half squared error averaged over the batch."""
    output, responses, pooled = _forward(counts, params)
    error = (output - targets) / len(targets)
    grad = (counts.T @ (error @ params[2].T)) * (responses > 0)
    return [_PATCHES.T @ grad, grad.sum(axis=0), pooled.T @ error, error.sum(axis=0)]


@dataclass
class TinyCNN:
    """Twelve trainable filters and a linear readout for Cf and St."""

    params: list[np.ndarray]
    center: np.ndarray
    scale: np.ndarray

    @classmethod
    def initialize(cls, labels, seed):
        rng = np.random.default_rng(seed)
        params = [
            rng.normal(0, 0.4, (9, 12)), rng.normal(0, 0.1, 12),
            rng.normal(0, 0.4, (12, 2)), np.zeros(2),
        ]
        return cls(params, labels.mean(axis=0), np.maximum(labels.std(axis=0), 1e-8))

    def fit(self, counts, labels, seed, steps=55):
        """Warm-start with a fresh bootstrap sample and fresh Adam moments."""
        if len(counts) != len(labels) or not len(labels) or not np.isfinite(labels).all():
            raise ValueError("Provide a finite label pair for each training image.")
        ids = np.random.default_rng(seed).integers(0, len(counts), size=len(counts))
        x = counts[ids]
        y = (labels[ids] - self.center) / self.scale
        first = [np.zeros_like(p) for p in self.params]
        second = [np.zeros_like(p) for p in self.params]
        for t in range(1, steps + 1):
            grads = _gradient(x, y, self.params)
            for i, (p, g) in enumerate(zip(self.params, grads)):
                first[i] = 0.9 * first[i] + 0.1 * g
                second[i] = 0.999 * second[i] + 0.001 * g**2
                m = first[i] / (1 - 0.9**t)
                v = second[i] / (1 - 0.999**t)
                p -= 0.025 * m / (np.sqrt(v) + 1e-8)

    def predict(self, counts):
        return _forward(counts, self.params)[0] * self.scale + self.center
