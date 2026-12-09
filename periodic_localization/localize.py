"""
Training-free manipulation localization from the periodic artifact pattern of the noise residual.

    image -> TV residual -> usable periodic pattern? (peak-to-median DCT ratio)
          -> dominant period p (24 x 24 analysis block) -> candidate block sizes that are multiples of p
          -> for each B: reference pattern, block correlation, 3 x 3 mean, 2-component GMM (host rule),
             saturated blocks to the median, 7 x 7 median, hysteresis mask, Tamper Index
          -> B with the largest Tamper Index -> fine-scale refinement of the mask
"""
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np
from skimage.filters import apply_hysteresis_threshold, threshold_otsu

from .blocks import block_correlation, pad, to_float
from .pattern import dominant_period, reference_pattern, residual, usable_ratio
from .probability import gmm_posterior, median, neutralize_saturated
from .refine import fine_scales, refine_mask
from .tamper_index import tamper_index

SMOOTHING = {'mean3': np.full((3, 3), 1 / 9), 'mean5': np.full((5, 5), 1 / 25), 'none': None}


@dataclass
class Params:
    tv_weight: float = .001                         # TV denoising weight lambda
    block_sizes: tuple = (8, 9, 12, 16)             # candidate block sizes S
    large_block_sizes: tuple = (16, 18, 24, 32)     # candidates for images above large_mpix megapixels
    large_mpix: float = 4.
    block_size: int = 0                             # > 0: fixed block size (no selection)
    period_block: int = 24                          # analysis block of the dominant period (0: off)
    usable_gate: float = 15.                        # minimum peak-to-median DCT ratio (0: off)
    refine: bool = True                             # fine-scale refinement of the mask
    smoothing: str = 'mean3'                        # filter of the correlation map: mean3 | mean5 | none
    median_size: int = 7                            # median filter of the probability map
    seed: float = .95                               # hysteresis seed level
    border_ring: int = 2                            # border ring (blocks) of the host rule
    ambiguity_margin: float = .1                    # host-rule margin below which polarity is ambiguous


@dataclass
class Result:
    usable: bool
    usable_ratio: float = None
    period: int = None
    block_size: int = None
    tamper_index: float = 0.
    margin: float = None
    ambiguous: bool = None
    candidates: dict = field(default_factory=dict)  # Tamper Index of every candidate block size
    refined_scales: list = field(default_factory=list)
    correlation_map: np.ndarray = None              # block grid of the selected B
    probability_map: np.ndarray = None              # block grid of the selected B
    mask: np.ndarray = None                         # refined grid (1/4 of the image) or block grid

    def mask_image(self, shape):
        """Binary mask (0/1) resized to an image shape (nearest neighbor)."""
        if self.mask is None:
            return np.zeros(shape[:2], np.uint8)
        return cv2.resize(self.mask.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)

    def probability_image(self, shape):
        if self.probability_map is None:
            return np.zeros(shape[:2], np.float32)
        return cv2.resize(self.probability_map.astype(np.float32), (shape[1], shape[0]),
                          interpolation=cv2.INTER_NEAREST)

    def summary(self):
        return {k: v for k, v in asdict(self).items() if not isinstance(v, np.ndarray) and v is not None}


def hysteresis(T, seed=.95):
    """Blocks with T >= max(seed, Otsu) grown through 8-connected blocks above the Otsu threshold."""
    if np.ptp(T) <= 0:
        return np.zeros(T.shape, np.uint8)
    low = threshold_otsu(T)
    high = max(seed, low)
    if not (T >= high).any():
        return (T > low).astype(np.uint8)
    return apply_hysteresis_threshold(T, low, high).astype(np.uint8)


def analyze(x, B, p, noise=None):
    """Maps at block size B. x: float image in [0, 1]; noise: residual of x (default: of the padded image)."""
    xp = pad(x, B)
    W = residual(xp, p.tv_weight) if noise is None else pad(noise, B)
    feature, pattern = reference_pattern(xp, W, B)
    F = block_correlation(feature, pattern)
    if SMOOTHING[p.smoothing] is not None:
        F = cv2.filter2D(F, -1, SMOOTHING[p.smoothing])
    T, margin = gmm_posterior(F, p.border_ring)
    T = median(neutralize_saturated(T, x), p.median_size)
    return dict(F=F, T=T, mask=hysteresis(T, p.seed), ti=tamper_index(T), margin=float(margin))


def localize(image, params=None):
    """Localize manipulations in a BGR (or grayscale) image, uint8 or float in [0, 1]."""
    p = params or Params()
    x = to_float(image)
    h, w = x.shape[:2]
    if p.block_size:
        sizes = [p.block_size]
    else:
        sizes = list(p.large_block_sizes if h * w > p.large_mpix * 1e6 else p.block_sizes)
    res = Result(usable=True)
    noise = None
    if p.usable_gate or p.period_block:
        noise = residual(x, p.tv_weight).astype(np.float32)
        if p.usable_gate:
            res.usable_ratio = usable_ratio(x, noise)
            if res.usable_ratio < p.usable_gate:        # no usable periodic pattern: no result
                res.usable = False
                return res
        if p.period_block:
            res.period = dominant_period(x, noise, p.period_block)
            if res.period and not p.block_size:
                sizes = [B for B in sizes if B % res.period == 0] or sizes
    out = {B: analyze(x, B, p) for B in sizes}
    best = max(out, key=lambda B: out[B]['ti'])
    r = out[best]
    res.block_size, res.tamper_index, res.margin = best, r['ti'], r['margin']
    res.ambiguous = r['margin'] < p.ambiguity_margin
    res.candidates = {B: o['ti'] for B, o in out.items()}
    res.correlation_map, res.probability_map, res.mask = r['F'], r['T'], r['mask']
    if p.refine and res.period:
        maps = [(Bf, analyze(x, Bf, p, noise)['T']) for Bf in fine_scales(res.period, best)]
        res.mask = refine_mask(r['mask'], best, maps, x.shape[:2], p.seed)
        res.refined_scales = [Bf for Bf, _ in maps]
    return res
