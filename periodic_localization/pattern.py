"""
Noise residual, reference pattern, and the frequency analysis of the pattern (DCT).

residual          W = I - TV(I), total-variation denoising (Chambolle), weight lambda
reference_pattern weighted average of the B x B blocks of W or |W| (weight 1 / (1 + var of the image block),
                  0 for saturated blocks); the form with the larger non-DC DCT coefficient is kept
usable_ratio      peak-to-median ratio of the non-DC |DCT| of the luminance pattern of a large analysis block:
                  tens to hundreds for a clear periodic trace; images below the gate (15) get no result
dominant_period   period of the strongest DCT coefficient of the pattern of a 24 x 24 block (24 = lcm(2, 3, 8):
                  Bayer CFA, period-3 resampling, JPEG grid), from its index k as 2B / k
"""
import numpy as np
from scipy.fft import dctn
from skimage.restoration import denoise_tv_chambolle

from .blocks import block_stack, pad

# Luminance row of the BGR -> YCbCr transform (ITU-R BT.601)
LUMA_BGR = np.array([0.114, 0.587, 0.299])
SATURATION = (.03, .97)                       # blocks with median luminance outside are not used
ANALYSIS_BLOCKS = (120, 96, 72, 48, 24)       # usable-pattern check: largest with at least 30 blocks
PERIOD_BLOCK = 24
PERIODS = (2, 3, 4, 6, 8, 12, 24)


def residual(img, tv_weight=.001):
    return img - denoise_tv_chambolle(img, weight=tv_weight, channel_axis=None if img.ndim == 2 else -1)


def luminance(x, dtype=np.float32):
    return x @ LUMA_BGR.astype(dtype) if x.ndim >= 3 and x.shape[-1] == 3 else x


def block_weights(img, B):
    blocks = block_stack(img, B)
    var = blocks.reshape(len(blocks), -1).var(axis=1)
    med = np.median(luminance(blocks).reshape(len(blocks), -1), axis=1)
    return np.where((med >= SATURATION[0]) & (med <= SATURATION[1]), 1 / (1 + var), 0.)


def peak_ac(pattern):
    """Largest non-DC coefficient of the orthonormal DCT of the luminance of a pattern."""
    c = dctn(np.asarray(luminance(pattern, np.float64), np.float32), norm='ortho')
    c[0, 0] = 0
    return np.abs(c).max()


def reference_pattern(img, noise, B):
    """(feature, pattern): the signed residual W or |W|, whichever pattern has the stronger periodic peak.
    img, noise: padded to multiples of B."""
    w = block_weights(img, B)
    candidates = []
    for D in (noise, np.abs(noise)):
        P = (np.tensordot(w, block_stack(D, B), axes=1) / np.sum(w)).astype(np.float32)
        candidates.append((D, P))
    return candidates[0] if peak_ac(candidates[0][1]) > peak_ac(candidates[1][1]) else candidates[1]


def usable_ratio(img, noise):
    h, w = img.shape[:2]
    Ba = next((B for B in ANALYSIS_BLOCKS if (h // B) * (w // B) >= 30), ANALYSIS_BLOCKS[-1])
    _, P = reference_pattern(pad(img, Ba), pad(noise, Ba), Ba)
    c = np.abs(dctn(luminance(P).astype(np.float64), norm='ortho')).ravel()[1:]
    return float(c.max() / np.median(c))


def dominant_period(img, noise, B=PERIOD_BLOCK):
    """Period (or None) of the strongest non-DC DCT coefficient of the luminance pattern of B x B blocks."""
    w = block_weights(img, B)
    keep = w > 0
    if keep.sum() < 2:
        return None
    w, best = w[keep], None
    for D in (noise, np.abs(noise)):
        Y = block_stack(np.ascontiguousarray(luminance(D)), B)[keep].astype(np.float64)
        c = dctn(np.tensordot(w, Y, axes=1) / w.sum(), norm='ortho')
        c[0, 0] = 0
        if best is None or np.abs(c).max() > np.abs(best).max():
            best = c
    u, v = np.unravel_index(np.abs(best).argmax(), best.shape)
    k = max(int(u), int(v), 1)
    return min(PERIODS, key=lambda p: abs(p - 2 * B / k))
