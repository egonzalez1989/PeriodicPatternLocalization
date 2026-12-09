"""
Synthetic test image: a scene sampled through an RGGB Bayer filter and demosaiced, with a rectangle taken from a
copy demosaiced on a lattice shifted by one pixel (a CFA-inconsistent splice). Writes the image and its mask.

python scripts/make_synthetic.py [out_folder]
"""
import os
import sys

import cv2
import numpy as np


def scene(h, w, seed):
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.uniform(40, 215, (h, w, 3)).astype(np.float32), (0, 0), 6)
    img += cv2.GaussianBlur(rng.normal(0, 25, (h, w, 3)).astype(np.float32), (0, 0), 1.5)
    return np.clip(img + rng.normal(0, 2, (h, w, 3)), 0, 255)


def bayer_demosaic(img, shift=0):
    """RGGB mosaic of a BGR image (with the lattice shifted by `shift` columns) and bilinear demosaicing."""
    img = np.roll(img, -shift, axis=1)
    raw = np.zeros(img.shape[:2], np.float32)
    raw[0::2, 0::2] = img[0::2, 0::2, 2]
    raw[0::2, 1::2] = img[0::2, 1::2, 1]
    raw[1::2, 0::2] = img[1::2, 0::2, 1]
    raw[1::2, 1::2] = img[1::2, 1::2, 0]
    out = cv2.cvtColor(np.clip(raw, 0, 255).astype(np.uint8), cv2.COLOR_BayerRG2BGR)   # RGGB pattern in OpenCV
    return np.roll(out, shift, axis=1)


def make(h=512, w=768, box=(160, 256, 352, 512), seed=0):
    host = bayer_demosaic(scene(h, w, seed))
    donor = bayer_demosaic(scene(h, w, seed + 1), shift=1)
    r0, c0, r1, c1 = box
    img, mask = host.copy(), np.zeros((h, w), np.uint8)
    img[r0:r1, c0:c1] = donor[r0:r1, c0:c1]
    mask[r0:r1, c0:c1] = 255
    return img, mask


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else 'examples'
    os.makedirs(out, exist_ok=True)
    img, mask = make()
    cv2.imwrite(os.path.join(out, 'synthetic.png'), img)
    cv2.imwrite(os.path.join(out, 'synthetic_mask.png'), mask)
    print('Wrote', os.path.join(out, 'synthetic.png'), 'and synthetic_mask.png')
