"""Block operations: padding, block stacks and block-wise Pearson correlation."""
import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def to_float(img):
    """Image as float32 in [0, 1] (8-bit input is divided by 255)."""
    img = np.asarray(img).astype(np.float32)
    return img / 255 if img.max() > 1 else img


def pad(data, B):
    """Replicate the bottom and right borders so that both sides are multiples of B."""
    h, w = data.shape[:2]
    if h % B == 0 and w % B == 0:
        return data
    return cv2.copyMakeBorder(data, 0, (B - h % B) % B, 0, (B - w % B) % B, cv2.BORDER_REPLICATE)


def block_stack(data, B):
    """Non-overlapping B x B blocks (row-major) as an array (K, B, B[, C])."""
    h, w = data.shape[0] // B * B, data.shape[1] // B * B
    d = data[:h, :w].reshape(h // B, B, w // B, B, *data.shape[2:])
    return np.swapaxes(d, 1, 2).reshape(-1, B, B, *data.shape[2:])


def block_correlation(data, pattern, eps=1e-12):
    """Pearson correlation between `pattern` (B x B [x C]) and every non-overlapping block of `data`.
    Blocks with zero variance get 0. Returns an (H / B, W / B) map."""
    B = pattern.shape[0]
    windows = sliding_window_view(data, (B, B), axis=(0, 1))[::B, ::B]      # (h, w, [C,] B, B)
    p = np.moveaxis(pattern, -1, 0) if pattern.ndim == 3 else pattern
    p = (p - p.mean()).astype(np.float64)
    axes = tuple(range(2, windows.ndim))
    n = p.size
    sx = windows.sum(axis=axes, dtype=np.float64)
    sub = 'ij' + 'abc'[:windows.ndim - 2]
    sxx = np.einsum(f'{sub},{sub}->ij', windows, windows, dtype=np.float64)
    cov = np.tensordot(windows, p, axes=(axes, tuple(range(p.ndim))))      # p has zero mean
    denom = np.sqrt(np.maximum(sxx - sx ** 2 / n, 0) * np.sum(p ** 2))
    return np.where(denom > eps, cov / np.maximum(denom, eps), 0.0)
