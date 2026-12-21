"""Rasterize the PAL_fluid team's channel geometry for a CNN or CFD case.

Adapted from flow_channel/PSO/nurbs.py and flow_channel/PSO/pparameters.py.
Both backends take the same 12 heights. The portable demo uses a periodic
uniform B-spline in x. The optional Splipy backend follows the original
control-point layout, knots and surface evaluation. Their masks can differ.
"""

from functools import lru_cache
from operator import index

import numpy as np
from scipy.interpolate import BSpline
from scipy.ndimage import label


DIM = 12  # Four interior rows, three independent heights per row.
_THRESHOLD = 0.15
_KNOTS = np.array([0, 0, 0, 0, 1, 2, 3, 3, 3, 3], dtype=float)


@lru_cache(maxsize=8)
def _demo_bases(height, width):
    """Cache the two one-dimensional basis matrices shared by a swarm."""
    # Clamped end knots keep both walls solid. Repeating three controls
    # extends the uniform cubic spline through its periodic seam in x.
    y = BSpline(_KNOTS, np.eye(6), 3)(np.linspace(0, 3, height))
    repeated = np.tile(np.eye(3), (2, 1))
    x = BSpline(np.arange(-3, 7), repeated, 3)(np.linspace(0, 3, width))
    return y, x


def _splipy_surface(interior, height, width):
    """Reconstruct the original 8 by 1 domain and sample its height field."""
    try:
        import splipy as sp
    except ImportError as exc:
        raise ImportError("The 'splipy' backend requires the optional splipy package.") from exc

    points = np.empty((6, 6, 3))
    points[:, :, 0] = np.arange(6) * (8.0 / 5)
    points[:, :, 1] = np.arange(6)[:, None] * (1.0 / 5)
    points[[0, -1], :, 2] = 1.0
    points[1:-1, :3, 2] = interior
    points[1:-1, 3:, 2] = interior[:, ::-1]
    u = sp.BSplineBasis(4, _KNOTS * 8 / 3)
    v = sp.BSplineBasis(4, _KNOTS / 3)
    surface = sp.Surface(u, v, points)
    # Preserve the source's in-place call convention for reproducibility.
    surface.make_periodic(continuity=2, direction=0)
    xyz = surface(np.linspace(0, 8, width), np.linspace(0, 1, height))
    return xyz[:, :, 2].T


def rasterize(parameters, shape=(32, 128), *, backend="demo"):
    """Return a uint8 [height, width] mask, with solid = 1 and fluid = 0.

    Coordinates include both endpoints. Use shape=(128, 512) for the
    original low-resolution grid. No vertical TIFF export flip is applied.
    """
    values = np.asarray(parameters, dtype=float)
    if values.shape != (DIM,) or not np.isfinite(values).all():
        raise ValueError(f"Expected {DIM} finite control heights in a flat vector.")
    height, width = map(index, shape)
    if height < 3 or width < 2:
        raise ValueError("A channel needs at least 3 rows and 2 columns.")
    interior = values.reshape(4, 3)
    if backend == "demo":
        y, x = _demo_bases(height, width)
        controls = np.ones((6, 3))
        controls[1:-1] = interior
        field = y @ controls @ x.T
    elif backend == "splipy":
        field = _splipy_surface(interior, height, width)
    else:
        raise ValueError("backend must be 'demo' or 'splipy'.")
    return (field > _THRESHOLD).astype(np.uint8)


def is_valid(mask):
    """Require one 4-connected fluid region and at most 90% blockage per x.

    As in the research filter, connectivity is tested on the finite image
    without joining its left and right edges.
    """
    image = np.asarray(mask)
    if image.ndim != 2 or not image.size or not ((image == 0) | (image == 1)).all():
        return False
    if np.any(image.sum(axis=0) > 0.9 * image.shape[0]):
        return False
    _, regions = label(image == 0)
    return regions == 1
