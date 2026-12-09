import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scripts'))
from make_synthetic import make  # noqa: E402

from periodic_localization import Params, localize  # noqa: E402
from periodic_localization.blocks import block_correlation  # noqa: E402
from periodic_localization.refine import fine_scales  # noqa: E402


def mcc(a, b):
    a, b = a.astype(bool), b.astype(bool)
    tp, tn, fp, fn = (a & b).sum(), (~a & ~b).sum(), (a & ~b).sum(), (~a & b).sum()
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / den if den else 0.


def test_synthetic_splice_is_localized():
    img, gt = make()
    r = localize(img)
    assert r.usable and r.period == 2 and r.block_size % 2 == 0
    assert mcc(r.mask_image(img.shape), gt > 0) > .8
    assert r.tamper_index > .5 and not r.ambiguous


def test_options_fixed_block_and_no_refinement():
    img, gt = make()
    r = localize(img, Params(block_size=12, refine=False, smoothing='none'))
    assert r.block_size == 12 and r.refined_scales == []
    assert r.mask.shape == (-(-img.shape[0] // 12), -(-img.shape[1] // 12))     # padded to multiples of 12


def test_no_usable_pattern_gives_no_result():
    img, _ = make()
    r = localize(img, Params(usable_gate=1e6))       # gate above any ratio: the image is rejected
    assert not r.usable and r.mask is None and r.tamper_index == 0
    assert r.mask_image(img.shape).sum() == 0


def test_block_correlation_matches_pearson():
    rng = np.random.default_rng(0)
    data, pattern = rng.normal(size=(16, 24)), rng.normal(size=(8, 8))
    c = block_correlation(data, pattern)
    assert c.shape == (2, 3)
    assert np.isclose(c[1, 2], np.corrcoef(data[8:16, 16:24].ravel(), pattern.ravel())[0, 1])


def test_fine_scales():
    assert fine_scales(2, 16) == [12, 8, 4]
    assert fine_scales(3, 12) == [9, 6]
    assert fine_scales(8, 16) == [8]
