#!/usr/bin/env python3
"""Step 3+4: turn images into flower photomosaics.

    python3 mosaic_cam.py --image test.jpg          # still photo -> test_mosaic.png

How one frame becomes a mosaic (all numpy, no per-patch Python loops):
  1. crop the frame to a whole number of TILE x TILE patches
  2. patch means: area-downscale the frame to (cols x rows); with an integer
     factor INTER_AREA is exactly the block mean, i.e. the same as
     frame.reshape(rows, T, cols, T, 3).mean(axis=(1, 3)), only ~10x faster
  3. quantize each mean colour to the 32-level LUT grid -> tile index
  4. tiles[idx] has shape (rows, cols, T, T, 3); transpose to
     (rows, T, cols, T, 3) and reshape back to a full image
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import cv2

from mosaic_common import resize_tiles


class Mosaic:
    STAGES = ("means", "lookup", "compose")

    def __init__(self, tiles_path, lut_path, tile=16, topk=1, blend=0.0, seed=0):
        data = np.load(tiles_path)
        self.tiles = np.ascontiguousarray(resize_tiles(data["tiles"], tile))
        self.lut = np.load(lut_path)
        if self.lut.max() >= len(self.tiles):
            sys.exit(f"{lut_path} doesn't match {tiles_path}: rerun build_lut.py")
        self.T = tile
        self.topk = max(1, min(topk, self.lut.shape[-1]))
        self.blend = float(np.clip(blend, 0, 1))
        levels = self.lut.shape[0]
        # 0..255 -> LUT cell, as a lookup table (works for any level count)
        self.qtab = (np.arange(256) * levels // 256).astype(np.intp)
        self.rng = np.random.default_rng(seed)
        self._pick = {}
        self.times = dict.fromkeys(self.STAGES, 0.0)

    def pick(self, rows, cols):
        """Which of the top-k candidates each patch uses. Fixed per patch
        position (not re-rolled each frame) so the live image doesn't flicker."""
        if self.topk == 1:
            return 0
        if (rows, cols) not in self._pick:
            self._pick[rows, cols] = self.rng.integers(0, self.topk, (rows, cols))
        return self._pick[rows, cols]

    def render(self, frame):
        T = self.T
        rows, cols = frame.shape[0] // T, frame.shape[1] // T
        frame = frame[:rows * T, :cols * T]
        t0 = time.perf_counter()

        small = cv2.resize(frame, (cols, rows), interpolation=cv2.INTER_AREA)
        t1 = time.perf_counter()

        q = self.qtab[small]                       # (rows, cols, 3) in B, G, R order
        idx = self.lut[q[..., 2], q[..., 1], q[..., 0], self.pick(rows, cols)]
        t2 = time.perf_counter()

        out = self.tiles[idx].transpose(0, 2, 1, 3, 4).reshape(rows * T, cols * T, 3)
        if self.blend > 0:
            true = cv2.resize(small, (cols * T, rows * T), interpolation=cv2.INTER_NEAREST)
            out = cv2.addWeighted(out, 1 - self.blend, true, self.blend, 0)
        t3 = time.perf_counter()

        for name, dt in zip(self.STAGES, (t1 - t0, t2 - t1, t3 - t2)):
            self.times[name] += dt
        return out


def orient(img, rotate, hflip):
    """Software rotate/flip (for still images and non-Pi sources)."""
    if rotate == 180:
        img = cv2.rotate(img, cv2.ROTATE_180)
    if hflip:
        img = cv2.flip(img, 1)
    return img


def run_image(args, mosaic):
    img = cv2.imdecode(np.fromfile(args.image, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"Can't read {args.image}")
    img = orient(img, args.rotate, args.hflip)
    t0 = time.perf_counter()
    out = mosaic.render(img)
    dt = time.perf_counter() - t0
    dest = args.out or str(Path(args.image).with_name(Path(args.image).stem + "_mosaic.png"))
    cv2.imwrite(dest, out)
    print(f"{img.shape[1]}x{img.shape[0]} -> {out.shape[1]}x{out.shape[0]} mosaic "
          f"in {dt * 1000:.1f} ms  "
          + "  ".join(f"{k} {v * 1000:.1f}" for k, v in mosaic.times.items())
          + f"  -> {dest}")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", help="process a still image instead of the camera")
    ap.add_argument("--out", help="output file for --image (default <name>_mosaic.png)")
    ap.add_argument("--tiles", default="tiles.npz")
    ap.add_argument("--lut", default="lut.npy")
    ap.add_argument("--tile", type=int, default=16, choices=(8, 16, 32), help="patch size px")
    ap.add_argument("--topk", type=int, default=1, help="tile randomness (1 = off, max 8)")
    ap.add_argument("--blend", type=float, default=0.0,
                    help="0..1, mix in the patch's true colour to hide colour gaps")
    ap.add_argument("--rotate", type=int, default=0, choices=(0, 180))
    ap.add_argument("--hflip", action="store_true")
    return ap.parse_args(argv)


def main():
    args = parse_args()
    mosaic = Mosaic(args.tiles, args.lut, args.tile, args.topk, args.blend)
    if args.image:
        run_image(args, mosaic)


if __name__ == "__main__":
    main()
