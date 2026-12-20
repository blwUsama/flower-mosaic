#!/usr/bin/env python3
"""Step 1 (offline, run once): build the flower tile library.

  * finds every photo under tiles_raw/ (recursively)
  * center-crops it to a square and shrinks it to TILE x TILE px
  * computes each tile's mean colour in CIE Lab
  * saves tiles.npz with   tiles: N x TILE x TILE x 3 uint8 (BGR)
                           means: N x 3 float32 (Lab)
  * prints a coverage report: which colour regions have no tile nearby

Tiles are stored at 32 px by default even though the live default is 16 px:
mosaic_cam.py shrinks them on load, so one build serves --tile 8/16/32.

    python3 build_tiles.py --download     # fetch the TensorFlow flower set first
    python3 build_tiles.py                # just (re)build from tiles_raw/
"""
import argparse
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import cv2

from mosaic_common import bgr_to_lab, nearest_k

TF_FLOWERS_URL = ("https://storage.googleapis.com/download.tensorflow.org/"
                  "example_images/flower_photos.tgz")
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


# --------------------------------------------------------------------------
# Download (optional)
# --------------------------------------------------------------------------
def _safe_members(tar, dest):
    """Skip links and anything that would escape dest (path traversal)."""
    dest = dest.resolve()
    for m in tar.getmembers():
        if not (m.isfile() or m.isdir()):
            continue
        if not (dest / m.name).resolve().is_relative_to(dest):
            continue
        yield m


def download_tf_flowers(raw_dir: Path):
    """TensorFlow 'flower_photos': ~3.7k Flickr photos, 5 classes, CC-BY 2.0."""
    if (raw_dir / "flower_photos").exists():
        print(f"{raw_dir / 'flower_photos'} already exists, skipping download")
        return
    raw_dir.mkdir(parents=True, exist_ok=True)
    tgz = raw_dir / "flower_photos.tgz"
    print(f"Downloading {TF_FLOWERS_URL} (~220 MB) ...")

    def hook(blocks, bs, total):
        if total > 0 and blocks % 200 == 0:
            print(f"\r  {min(blocks * bs, total) / 1e6:6.1f} / {total / 1e6:.1f} MB",
                  end="", flush=True)

    urllib.request.urlretrieve(TF_FLOWERS_URL, tgz, hook)
    print("\nExtracting ...")
    with tarfile.open(tgz) as tar:
        tar.extractall(raw_dir, members=list(_safe_members(tar, raw_dir)))
    tgz.unlink()
    print("Done. Photo credits/licence: tiles_raw/flower_photos/LICENSE.txt")


# --------------------------------------------------------------------------
# Tiles
# --------------------------------------------------------------------------
def load_photo(path: Path):
    # Big photos (phone pictures) decode much faster at reduced scale, and we
    # only need a few dozen pixels anyway.
    size = path.stat().st_size
    flag = (cv2.IMREAD_REDUCED_COLOR_8 if size > 3_000_000 else
            cv2.IMREAD_REDUCED_COLOR_2 if size > 600_000 else cv2.IMREAD_COLOR)
    data = np.fromfile(str(path), np.uint8)  # works with non-ASCII paths too
    return cv2.imdecode(data, flag)


def square_tile(img, size):
    """Center-crop to a square, then area-resize to size x size."""
    h, w = img.shape[:2]
    s = min(h, w)
    y, x = (h - s) // 2, (w - s) // 2
    return cv2.resize(img[y:y + s, x:x + s], (size, size), interpolation=cv2.INTER_AREA)


def lab_means(tiles, chunk=2048):
    """Per-tile mean colour in Lab (convert every pixel, then average).
    Chunked so tens of thousands of tiles fit comfortably in the Pi's RAM."""
    n, t = tiles.shape[:2]
    out = np.empty((n, 3), np.float32)
    for s in range(0, n, chunk):
        part = tiles[s:s + chunk]
        out[s:s + len(part)] = bgr_to_lab(part.reshape(-1, 3)).reshape(len(part), t * t, 3).mean(1)
    return out


# --------------------------------------------------------------------------
# Augmentation: fill the colours flowers don't come in
# --------------------------------------------------------------------------
def augment(tiles, hue_steps=6, seed=0):
    """Real flower photos are mostly red/yellow/pink/white, so add variants:

      * hue-rotated copies of every colourful tile (a red rose becomes a
        blue, green, violet ... rose; texture and shading stay real)
      * darkened copies (x0.3 and x0.55) of a random third each, for
        shadows and dark shades of every hue
      * grey versions at full, half and ~1/5 brightness, for neutrals
        from white down to near-black
    """
    rng = np.random.default_rng(seed)
    t = tiles.shape[1]
    tall = lambda a: a.reshape(-1, t, 3)          # tile stack as one tall image
    back = lambda a: a.reshape(-1, t, t, 3)
    dim = lambda a, f: back(cv2.convertScaleAbs(tall(a), alpha=f))

    lab = lab_means(tiles)
    colourful = tiles[np.hypot(lab[:, 1], lab[:, 2]) > 15]
    color = [tiles]
    if hue_steps > 1 and len(colourful):
        hsv = cv2.cvtColor(tall(colourful), cv2.COLOR_BGR2HSV)
        for k in range(1, hue_steps):
            h = hsv.copy()
            h[..., 0] = (h[..., 0].astype(np.int16) + k * 180 // hue_steps) % 180
            color.append(back(cv2.cvtColor(h, cv2.COLOR_HSV2BGR)))
    color = np.concatenate(color)

    perm = rng.permutation(len(color))
    third = len(color) // 3
    gray = back(cv2.cvtColor(cv2.cvtColor(tall(tiles), cv2.COLOR_BGR2GRAY),
                             cv2.COLOR_GRAY2BGR))
    return np.concatenate([color,
                           dim(color[perm[:third]], 0.3),
                           dim(color[perm[third:2 * third]], 0.55),
                           gray, dim(gray, 0.5), dim(gray, 0.22)])


# --------------------------------------------------------------------------
# Coverage report
# --------------------------------------------------------------------------
HUES = ["red", "orange", "yellow", "lime", "green", "teal",
        "cyan", "azure", "blue", "violet", "magenta", "pink"]
NEUTRALS = ["black", "dark gray", "light gray", "white"]


def bucket_names(bgr):
    """Name each BGR colour: a neutral (by lightness) or one of 12 hues."""
    bgr = np.asarray(bgr, np.float32).reshape(-1, 3)
    lab = bgr_to_lab(bgr)
    hsv = cv2.cvtColor((bgr / 255).reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    hue_i = (((hsv[:, 0] + 15) % 360) // 30).astype(int)          # 0 = red
    neut_i = np.clip(lab[:, 0] // 25, 0, 3).astype(int)
    return np.where(chroma < 12, np.array(NEUTRALS)[neut_i], np.array(HUES)[hue_i])


def sample_distances(means, levels=16):
    """Sample a 16x16x16 RGB grid; delta-E from each sample to its closest tile."""
    v = (np.arange(levels) + 0.5) * (256 / levels)
    b, g, r = np.meshgrid(v, v, v, indexing="ij")
    samples = np.stack([b, g, r], -1).reshape(-1, 3)
    return samples, nearest_k(bgr_to_lab(samples), means, 1)[1][:, 0]


def gap_stats(means, gap=15.0):
    d = sample_distances(means)[1]
    return np.median(d), 100 * (d > gap).mean()


def coverage_report(tiles, means, gap=15.0):
    """Big distances = colours the mosaic can't reproduce."""
    samples, d = sample_distances(means)
    names = bucket_names(samples)
    tile_names = bucket_names(tiles.reshape(len(tiles), -1, 3).mean(1))

    print(f"\nColour coverage  (delta-E to nearest tile; >{gap:.0f} is a visible gap)")
    print(f"{'region':<11}{'tiles':>7}{'median':>8}{'worst':>7}  gap%")
    gaps = []
    for name in NEUTRALS + HUES:
        sel = names == name
        if not sel.any():
            continue
        med, worst = np.median(d[sel]), d[sel].max()
        pct = 100 * (d[sel] > gap).mean()
        bar = "#" * int(round(pct / 5))
        print(f"{name:<11}{(tile_names == name).sum():>7}{med:>8.1f}{worst:>7.1f}  {pct:3.0f}% {bar}")
        if med > gap:
            gaps.append(name)
    print(f"\nOverall: median delta-E {np.median(d):.1f}, "
          f"{100 * (d > gap).mean():.0f}% of colour space is a gap.")
    if gaps:
        print("Weak regions: " + ", ".join(gaps) +
              ".  Add photos with these colours to tiles_raw/, or use --correct.")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="tiles_raw", help="folder of photos (recursive)")
    ap.add_argument("--out", default="tiles.npz")
    ap.add_argument("--tile", type=int, default=32, help="stored tile size in px")
    ap.add_argument("--max", type=int, default=0, help="use at most N photos (0 = all)")
    ap.add_argument("--hue-steps", type=int, default=6,
                    help="hue-rotated copies around the colour wheel, plus dark/grey "
                         "variants (0 = photos only, no variants)")
    ap.add_argument("--download", action="store_true",
                    help="download the TensorFlow flower_photos set into --src first")
    args = ap.parse_args()

    src = Path(args.src)
    if args.download:
        download_tf_flowers(src)

    paths = sorted(p for p in src.rglob("*") if p.suffix.lower() in EXTS)
    if args.max:
        paths = paths[:args.max]
    if not paths:
        sys.exit(f"No photos found under {src}/  (try --download)")

    print(f"Making {args.tile}px tiles from {len(paths)} photos ...")
    t0 = time.time()
    tiles, bad = [], 0
    for i, p in enumerate(paths, 1):
        img = load_photo(p)
        if img is None or min(img.shape[:2]) < 8:
            bad += 1
            continue
        tiles.append(square_tile(img, args.tile))
        if i % 500 == 0:
            print(f"  {i}/{len(paths)}")
    tiles = np.stack(tiles)
    n_photos = len(tiles)
    if args.hue_steps > 0:
        before = lab_means(tiles)
        tiles = augment(tiles, args.hue_steps)
    means = lab_means(tiles)
    np.savez_compressed(args.out, tiles=tiles, means=means)
    print(f"Saved {len(tiles)} tiles ({n_photos} photos"
          + (" + hue/dark/grey variants" if args.hue_steps > 0 else "")
          + f") to {args.out}, {bad} unreadable skipped, {time.time() - t0:.1f}s")

    if args.hue_steps > 0:
        med, pct = gap_stats(before)
        print(f"\nPhotos alone: median delta-E {med:.1f}, {pct:.0f}% of colour space is a gap")
    coverage_report(tiles, means)


if __name__ == "__main__":
    main()
