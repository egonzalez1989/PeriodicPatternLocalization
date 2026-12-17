"""
Trace-style forgeries from RAW images (Bammey et al., Non-semantic evaluation of image
forensics tools: methodology and database, WACV 2022), with the authors' scripts from
https://github.com/qbammey/trace (clone it and pass its scripts folder with --trace-scripts).

Requirements of the Trace scripts: rawpy, imageio, Pillow, NumPy, OpenCV, scikit-image.

Each RAW image is developed twice with pipelines that differ in a single cue, and the two
results are merged inside a mask. Six cues: cfa_grid (Bayer grid), cfa_alg (demosaicing
algorithm and grid), noise (added sensor noise level), jpeg_grid (JPEG grid alignment),
jpeg_quality (JPEG quality and grid) and hybrid_select (2-3 of the above). Two masks per
image: endo (an object of the image) and exo (the object mask of another image).

The authors' scripts are copied to WORK/scripts and run unchanged except for:
  - process_nef.py: output (half the RAW resolution, as in the original scripts) cropped to
    the central CROP region, or to the largest multiple of 16 that fits (on a 16-pixel grid,
    so the CFA and JPEG phases are unchanged), resumable, optionally sharded (TRACE_SHARD=i/n);
    the hybrid pipelines are saved as hybrid_select_p_{0,1}.png, the names jpeg_hybrid.py
    reads (as released, jpeg_hybrid.py skips them and the hybrid set gets no JPEG step)
  - segment.py (PyTorch-Encoding EncNet on CUDA) is replaced by a CPU Felzenszwalb
    segmentation; the readme allows other segmentations
  - create_forgery_masks.py: np.product -> np.prod (removed in NumPy 2)

Output in the benchmark layout: OUT/{Tampered,Ground,Pristine}/<cue>/ with <image>_endo.png,
<image>_exo.png (and the masks of the same names); Pristine/<cue>/<image>.png is the
unmerged pipeline 0 image. Files are symlinks to WORK/images (copies where the file
system has no symlinks).

Usage: python scripts/trace_generate.py OUT RAW_DIR [RAW_DIR ...] --trace-scripts trace/scripts
                                       [--crop 1536x2048] [--jobs 4]
"""
import argparse, glob, os, re, shutil, subprocess, sys

import numpy as np

SCRIPTS = 'trace/scripts'                         # set by --trace-scripts
CUES = {'cfa_grid': 'cfa_0', 'cfa_alg': 'cfa_0', 'noise': 'noise_0', 'jpeg_grid': 'jpeg_grid_0',
        'jpeg_quality': 'jpeg_quality_0', 'hybrid_select': 'hybrid_select_0'}
GT_SCRIPTS = ['make_gt_global.py', 'make_gt_noise.py', 'make_gt_cfa.py', 'make_gt_jpeg.py', 'make_gt_hybrid.py']
POST_SCRIPTS = ['jpeg_grid.py', 'jpeg_quality.py', 'jpeg_hybrid.py']


def patch(text, old, new):
    assert old in text, old
    return text.replace(old, new)


def copy_scripts(work):
    dst = os.path.join(work, 'scripts')
    os.makedirs(dst, exist_ok=True)
    for f in glob.glob(os.path.join(SCRIPTS, '*.py')):
        shutil.copy(f, dst)
    p = os.path.join(dst, 'process_nef.py')
    s = open(p).read()
    s = patch(s, "    cut = post[fδy:Y - padding, fδx:X - padding]\n    return cut",
              "    cut = post[fδy:Y - padding, fδx:X - padding]\n    return crop(cut)")
    s = patch(s, "\nif __name__ == \"__main__\":",
              "\ndef crop(img):\n"
              "    h, w = map(int, os.environ['TRACE_CROP'].split('x'))\n"
              "    h, w = min(h, img.shape[0] // 16 * 16), min(w, img.shape[1] // 16 * 16)\n"
              "    y0, x0 = (img.shape[0] - h) // 2 // 16 * 16, (img.shape[1] - w) // 2 // 16 * 16\n"
              "    return img[y0:y0 + h, x0:x0 + w]\n\n"
              "\nif __name__ == \"__main__\":")
    s = patch(s, "from pathlib import Path\n", "import os\nfrom pathlib import Path\n")
    s = patch(s, "    folders = sorted(Path('../images/').glob('*'))\n",
              "    folders = sorted(Path('../images/').glob('*'))\n"
              "    i, n = map(int, os.environ.get('TRACE_SHARD', '0/1').split('/'))\n"
              "    folders = [f for f in folders[i::n] if not (f / 'hybrid_select_p_1.png').exists()]\n")
    s = patch(s, "imageio.imsave(folder / 'hybrid_select_0.png', hybrid_select_0)",
              "imageio.imsave(folder / 'hybrid_select_p_0.png', hybrid_select_0)")
    s = patch(s, "imageio.imsave(folder / 'hybrid_select_1.png', hybrid_select_1)",
              "imageio.imsave(folder / 'hybrid_select_p_1.png', hybrid_select_1)")
    open(p, 'w').write(s)
    p = os.path.join(dst, 'create_forgery_masks.py')
    s = patch(open(p).read(), 'np.product(', 'np.prod(')
    open(p, 'w').write(s)
    return dst


def segment(folder, scale=500, min_frac=.005, factor=4):
    """CPU replacement of segment.py: Felzenszwalb segments, one color per segment."""
    import cv2
    from skimage.segmentation import felzenszwalb
    out = os.path.join(folder, 'segmentation.png')
    if os.path.exists(out):
        return
    img = cv2.imread(os.path.join(folder, 'cfa_0.png'))
    small = cv2.resize(img, (img.shape[1] // factor, img.shape[0] // factor), interpolation=cv2.INTER_AREA)
    labels = felzenszwalb(small[..., ::-1], scale=scale, sigma=.8, min_size=int(min_frac * small[..., 0].size))
    labels = cv2.resize(labels.astype(np.int32), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    colors = np.random.default_rng(0).permutation(256 ** 3 - 1)[:labels.max() + 1] + 1
    rgb = np.stack([(colors[labels] >> s) & 255 for s in (16, 8, 0)], -1).astype(np.uint8)
    cv2.imwrite(out, rgb[..., ::-1])


def run(script, cwd, env=None):
    print(f'== {script}', flush=True)
    subprocess.run([sys.executable, script], cwd=cwd, check=True, env=dict(os.environ, **(env or {})))


def link(src, dst):
    """Symlink, or copy on file systems without symlinks (exFAT, NTFS drives)."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(dst):
        if os.path.getsize(dst) == os.path.getsize(src):
            return
        os.remove(dst)
    try:
        os.symlink(os.path.abspath(src), dst)
    except OSError:
        shutil.copyfile(src, dst)


def export(work, out):
    folders = sorted(glob.glob(os.path.join(work, 'images', '*')))
    n = 0
    for f in folders:
        name = os.path.basename(f)
        for cue, pristine in CUES.items():
            for mask in ('endo', 'exo'):
                img = os.path.join(f, f'{cue}_{mask}.png')
                if os.path.exists(img):
                    link(img, os.path.join(out, 'Tampered', cue, f'{name}_{mask}.png'))
                    link(os.path.join(f, f'mask_{mask}.png'), os.path.join(out, 'Ground', cue, f'{name}_{mask}.png'))
                    n += 1
            link(os.path.join(f, pristine + '.png'), os.path.join(out, 'Pristine', cue, f'{name}.png'))
    print(f'{n} tampered images exported to {out}')


def main(out, raw_dirs, crop, jobs):
    work = os.path.join(out, 'work')
    raws = sorted(f for d in raw_dirs for f in glob.glob(os.path.join(d, '**', '*'), recursive=True)
                  if re.search(r'\.nef$', f, re.I))
    raws = raws[:len(raws) // 2 * 2]                 # create_forgery_masks.py pairs the images
    for f in raws:
        name = os.path.splitext(os.path.basename(f))[0]
        if name == 'original':                       # Trace layout: <name>/original.NEF
            name = os.path.basename(os.path.dirname(f))
        link(f, os.path.join(work, 'images', name, 'original.NEF'))
    print(f'{len(raws)} RAW images')
    scripts = copy_scripts(work)
    if not os.path.exists(os.path.join(work, 'images', os.path.splitext(os.path.basename(raws[0]))[0],
                                       'gt_hybrid_select.txt')):
        for s in GT_SCRIPTS:
            run(s, scripts)
    env = dict(TRACE_CROP=crop)
    procs = [subprocess.Popen([sys.executable, 'process_nef.py'], cwd=scripts,
                              env=dict(os.environ, TRACE_SHARD=f'{i}/{jobs}', **env)) for i in range(jobs)]
    assert all(p.wait() == 0 for p in procs)
    for s in POST_SCRIPTS:
        run(s, scripts)
    for f in sorted(glob.glob(os.path.join(work, 'images', '*'))):
        segment(f)
    run('create_forgery_masks.py', scripts)
    run('merge_images.py', scripts)
    export(work, out)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out')
    p.add_argument('raw_dirs', nargs='+')
    p.add_argument('--crop', default='1536x2048', help='HxW of the central crop')
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--trace-scripts', default=SCRIPTS, help='scripts folder of the Trace repository')
    a = p.parse_args()
    SCRIPTS = a.trace_scripts
    main(a.out, a.raw_dirs, a.crop, a.jobs)
