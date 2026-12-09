"""
Fine-scale refinement of the binary mask through the smaller multiples of the period.

Scales: multiples of the period p in [4, 12] (at most three) smaller than the selected block size, largest first.
On a grid of 1/4 of the image, at each scale: seeds are the blocks with T >= 0.95 inside the current mask; they
grow (hysteresis) through the blocks above the Otsu threshold of T, within the current mask dilated by one block of
the previous scale. A scale without seeds is skipped, so the refinement never adds regions outside the mask.
"""
import cv2
import numpy as np
from scipy import ndimage
from skimage.filters import threshold_otsu

FINE_RANGE = (4, 12)
GRID = 4


def fine_scales(period, below):
    v = [B for B in range(FINE_RANGE[0], FINE_RANGE[1] + 1) if period and B % period == 0]
    v = v if len(v) <= 3 else [v[0], v[len(v) // 2], v[-1]]
    return sorted([B for B in v if B < below], reverse=True)


def _resize(a, shape, nearest):
    return cv2.resize(a.astype(np.float32), (shape[1], shape[0]),
                      interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR)


def refine_mask(mask, B0, maps, image_shape, seed=.95):
    """mask: binary block mask at block size B0; maps: [(B, T_B)] for the finer scales, largest first."""
    shape = (max(1, image_shape[0] // GRID), max(1, image_shape[1] // GRID))
    M, prev = _resize(mask, shape, True) > 0, B0
    for B, T in maps:
        T = _resize(T, shape, False)
        if not M.any() or np.ptp(T) <= 0:
            continue
        seeds = (T >= seed) & M
        if not seeds.any():
            continue
        roi = ndimage.binary_dilation(M, iterations=max(1, int(round(prev / GRID))))
        grow = (T > threshold_otsu(T)) & roi
        M, prev = ndimage.binary_propagation(seeds & grow, mask=grow), B
    return M.astype(np.uint8)
