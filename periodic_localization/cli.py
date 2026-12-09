"""Command line: localize manipulations in one image and save the mask, the probability map and a JSON report."""
import argparse
import json
import os

import cv2
import numpy as np

from .localize import SMOOTHING, Params, localize


def _sizes(s):
    return tuple(int(v) for v in s.split(',') if v)


def parse_args(argv=None):
    d = Params()
    a = argparse.ArgumentParser(prog='periodic-localization', description=__doc__,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    a.add_argument('image', help='input image (uncompressed or JPEG; 16-bit images are read as 8-bit)')
    a.add_argument('-o', '--out', default='results', help='output folder')
    a.add_argument('--gt', help='ground-truth mask (white = manipulated): also report F1, IoU and MCC')
    g = a.add_argument_group('method parameters (defaults: the configuration of the article)')
    g.add_argument('--tv-weight', type=float, default=d.tv_weight, help='TV denoising weight lambda')
    g.add_argument('--block-sizes', type=_sizes, default=d.block_sizes, help='candidate block sizes')
    g.add_argument('--large-block-sizes', type=_sizes, default=d.large_block_sizes,
                   help='candidate block sizes for large images')
    g.add_argument('--large-mpix', type=float, default=d.large_mpix, help='megapixels above which an image is large')
    g.add_argument('--block-size', type=int, default=d.block_size, help='fixed block size (0: automatic selection)')
    g.add_argument('--period-block', type=int, default=d.period_block,
                   help='analysis block of the dominant period (0: no period restriction, no refinement)')
    g.add_argument('--usable-gate', type=float, default=d.usable_gate,
                   help='minimum peak-to-median DCT ratio of a usable pattern (0: off)')
    g.add_argument('--no-refine', dest='refine', action='store_false', help='no fine-scale refinement')
    g.add_argument('--smoothing', choices=list(SMOOTHING), default=d.smoothing, help='filter of the correlation map')
    g.add_argument('--median-size', type=int, default=d.median_size, help='median filter of the probability map')
    g.add_argument('--seed', type=float, default=d.seed, help='hysteresis seed level')
    g.add_argument('--border-ring', type=int, default=d.border_ring, help='border ring (blocks) of the host rule')
    return a.parse_args(argv)


def _metrics(mask, gt):
    tp, fp = float(np.sum(mask & gt)), float(np.sum(mask & ~gt))
    fn, tn = float(np.sum(~mask & gt)), float(np.sum(~mask & ~gt))
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return dict(f1=2 * tp / max(2 * tp + fp + fn, 1), iou=tp / max(tp + fp + fn, 1),
                mcc=(tp * tn - fp * fn) / den if den > 0 else 0.)


def main(argv=None):
    a = parse_args(argv)
    img = cv2.imread(a.image, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f'cannot read {a.image}')
    params = Params(**{k: getattr(a, k.replace('-', '_')) for k in Params.__dataclass_fields__ if hasattr(a, k)})
    r = localize(img, params)

    os.makedirs(a.out, exist_ok=True)
    stem = os.path.join(a.out, os.path.splitext(os.path.basename(a.image))[0])
    mask = r.mask_image(img.shape)
    prob = r.probability_image(img.shape)
    cv2.imwrite(stem + '_mask.png', mask * 255)
    cv2.imwrite(stem + '_prob.png', cv2.applyColorMap((prob * 255).astype(np.uint8), cv2.COLORMAP_INFERNO))
    overlay = img.copy()
    overlay[mask > 0] = (.5 * overlay[mask > 0] + .5 * np.array([0, 0, 255])).astype(np.uint8)
    cv2.imwrite(stem + '_overlay.png', overlay)

    report = dict(image=a.image, parameters=vars(params), **r.summary())
    if a.gt:
        gt = cv2.imread(a.gt, cv2.IMREAD_GRAYSCALE)
        m = cv2.resize(mask, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        report['metrics'] = _metrics(m, gt > 127)
    with open(stem + '.json', 'w') as f:
        json.dump(report, f, indent=2, default=lambda v: v.item() if hasattr(v, 'item') else str(v))

    if not r.usable:
        print(f'No usable periodic pattern (ratio {r.usable_ratio:.1f} < {params.usable_gate}): no result.')
    else:
        amb = ' (polarity ambiguous)' if r.ambiguous else ''
        print(f'Tamper Index {r.tamper_index:.3f}{amb} | period {r.period} | block size {r.block_size} | '
              f'refined at {r.refined_scales} | flagged area {mask.mean():.1%}')
    if a.gt:
        print('F1 {f1:.3f}  IoU {iou:.3f}  MCC {mcc:.3f}'.format(**report['metrics']))
    print(f'Saved {stem}_mask.png, _prob.png, _overlay.png, .json')


if __name__ == '__main__':
    main()
