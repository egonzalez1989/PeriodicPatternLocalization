"""
Region-based Tamper Index: image-level ranking score in [0, 1] of a probability map T.

T is thresholded at 0.5, regions smaller than 0.1 % of the map are discarded, and each region i is scored by
mu_i * (C_i F_i E_i)^(1/3), with mu_i its mean probability, C_i = min(4 pi A / P^2, 1) (isoperimetric ratio),
F_i = sqrt(eroded area / area) (disk of radius 1), and E_i = max(tanh(mu_i / mu_out - 1), 0). The index is the
area-weighted mean of the region scores (0 without regions).
"""
import numpy as np
from scipy.ndimage import binary_erosion
from skimage.measure import label, regionprops
from skimage.morphology import disk


def tamper_index(T, threshold=.5, min_region_frac=.001, erosion_radius=1):
    T = np.clip(np.asarray(T, float), 1e-4, 1 - 1e-4)
    N = T.size
    min_px, total = max(1, int(min_region_frac * N)), T.sum()
    labeled = label(T >= threshold, connectivity=2)
    areas, scores = [], []
    for rp in regionprops(labeled, intensity_image=T):
        if rp.area < min_px:
            continue
        A = int(rp.area)
        r0, c0, r1, c1 = rp.bbox
        mask = np.pad(labeled[r0:r1, c0:c1] == rp.label, erosion_radius + 1)
        mu = float(rp.intensity_mean)
        mu_out = (total - mu * A) / (N - A) if N > A else threshold
        C = min(4 * np.pi * A / rp.perimeter ** 2, 1.) if rp.perimeter > 0 else 1.
        F = float(np.sqrt(binary_erosion(mask, structure=disk(erosion_radius)).sum() / A))
        E = max(float(np.tanh(mu / (mu_out + 1e-8) - 1)), 0.)
        areas.append(A)
        scores.append(mu * (C * F * E) ** (1 / 3))
    return float(np.dot(areas, scores) / sum(areas)) if areas else 0.
