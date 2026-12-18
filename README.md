# Training-free manipulation localization from periodic artifact patterns

Reference implementation of the method of the article *Training-Free Image Manipulation Localization via
Periodic Artifact Patterns of the Noise Residual* (under review). It localizes spliced, copied or otherwise
manipulated regions in a single image, with no training and no reference images, by finding the blocks whose
noise residual does not share the periodic pattern of the rest of the image (color filter array demosaicing,
the JPEG block grid, resampling).

## How it works

1. **Noise residual** `W = I − TV(I)`, with total-variation denoising of weight λ = 0.001.
2. **Usable pattern.** The reference pattern of a large analysis block (the largest of 120, 96, 72, 48, 24 with
   at least 30 blocks) is transformed with the DCT. If its largest coefficient is less than 15 times the median
   one, the image has no usable periodic trace and **no result** is given.
3. **Dominant period** `p` from the strongest DCT coefficient of the pattern of 24 × 24 blocks
   (24 = lcm(2, 3, 8)). Candidate block sizes: the multiples of `p` in {8, 9, 12, 16}
   ({16, 18, 24, 32} above 4 megapixels).
4. For each candidate block size `B`:
   - **reference pattern**: weighted average of the `B × B` blocks of `W` or `|W|` (weight `1 / (1 + variance)`,
     saturated blocks skipped), the form with the stronger periodic peak;
   - **correlation map**: Pearson correlation of each block with the pattern, 3 × 3 mean filter;
   - **probability map**: two-component Gaussian mixture; the host is the part with the larger
     area fraction + border share, and the other part is the tampered one; saturated blocks get the median;
     7 × 7 median filter;
   - **mask** by hysteresis thresholding (seeds `T ≥ 0.95`, growth above the Otsu threshold);
   - **Tamper Index**: image-level score in [0, 1] from the size, shape and contrast of the suspect regions.
5. The block size with the largest Tamper Index is kept, and its mask is **refined** at the smaller multiples
   of `p` (down to 4 pixels): seeds inside the mask grow by hysteresis within the mask dilated by one block.

## Installation

```bash
git clone https://github.com/egonzalez1989/PeriodicPatternLocalization.git
cd PeriodicPatternLocalization
python -m venv .venv && source .venv/bin/activate
pip install -e .            # or: pip install -r requirements.txt
```

Python ≥ 3.9 with NumPy, SciPy, scikit-image, scikit-learn and OpenCV.

## Usage

```bash
# One image (results in ./results): mask, probability map, overlay and a JSON report
periodic-localization image.tif

# Same, with a ground-truth mask (white = manipulated): also prints F1, IoU and MCC
periodic-localization image.tif --gt mask.png -o out

# Without installing
python scripts/localize_image.py image.tif

# Synthetic example: a CFA-inconsistent splice
python scripts/make_synthetic.py examples
periodic-localization examples/synthetic.png --gt examples/synthetic_mask.png
```

Example output:

```
Tamper Index 0.943 | period 2 | block size 16 | refined at [12, 8, 4] | flagged area 13.3%
F1 0.967  IoU 0.935  MCC 0.962
```

### Options

The defaults are the configuration of the article.

| Option | Default | Meaning |
|---|---|---|
| `--tv-weight` | 0.001 | TV denoising weight λ |
| `--block-sizes` | 8,9,12,16 | candidate block sizes |
| `--large-block-sizes` | 16,18,24,32 | candidates for images above `--large-mpix` |
| `--large-mpix` | 4 | megapixels above which an image is large |
| `--block-size` | 0 | fixed block size (0: automatic selection) |
| `--period-block` | 24 | analysis block of the dominant period (0: no period restriction, no refinement) |
| `--usable-gate` | 15 | minimum peak-to-median DCT ratio (0: always give a result) |
| `--no-refine` | | keep the mask of the selected block size |
| `--smoothing` | mean3 | filter of the correlation map: `mean3`, `mean5`, `none` |
| `--median-size` | 7 | median filter of the probability map (1: off) |
| `--seed` | 0.95 | hysteresis seed level |
| `--border-ring` | 2 | border ring (in blocks) of the host rule |

### Outputs

For `image.tif`, in the output folder:

- `image_mask.png`: binary mask at image size (white = manipulated);
- `image_prob.png`: tampering probability map of the selected block size (color map);
- `image_overlay.png`: the mask over the image;
- `image.json`: usable-pattern ratio, period, selected block size and the Tamper Index of every candidate,
  Tamper Index, host-rule margin, `ambiguous` (margin < 0.1: the host could not be identified), refined
  scales, the parameters and, with `--gt`, the metrics.

### Python

```python
import cv2
from periodic_localization import Params, localize

img = cv2.imread('image.tif')                       # BGR
r = localize(img)                                   # or localize(img, Params(block_size=12, refine=False))
if r.usable:
    print(r.tamper_index, r.period, r.block_size, r.ambiguous)
    mask = r.mask_image(img.shape)                  # 0/1 at image size
    prob = r.probability_image(img.shape)
```

## Scope and limitations

- The method needs a periodic trace that differs between the manipulated region and its host. It is most
  accurate when a demosaicing trace survives (uncompressed or high-quality images straight from the camera).
- Recompression, blurring or strong resizing of the whole image after the manipulation removes the trace;
  such images usually get no result or a mask at chance level.
- The tampered part is identified by a spatial prior (the host is larger and covers more of the border).
  Forgeries that cover most of the image or of its border are inverted; the `ambiguous` flag marks the cases
  where the prior cannot decide.
- The Tamper Index is a ranking score, not a calibrated probability.

## Tests

```bash
pip install -e .[test]
pytest
```

## Trace-style forgeries

The 648 forgeries of the article that differ from their host in a single cue (CFA grid, demosaicing
algorithm, noise level, JPEG grid, JPEG quality, or a mix) are available at https://doi.org/10.17632/sydvnfpsvm.1 (Mendeley Data, CC BY-NC 4.0).
`scripts/trace_generate.py` regenerates them from RAW images with the scripts of the Trace database
(https://github.com/qbammey/trace).

## Citation

If you use this code, please cite the article:

> E. González-Fernández, *Training-Free Image Manipulation Localization via Periodic Artifact Patterns of
> the Noise Residual*, submitted to Signal Processing.

## License

MIT (see `LICENSE`).
