#!/usr/bin/env python3
"""Step 2 (offline): precompute "which tile for which colour".

RGB is quantized to 32 levels per channel, which gives a 32x32x32 grid of
colour cells. For each cell centre we find the nearest tiles by Lab distance
and store their indices in lut.npy, shape (32, 32, 32, K), indexed [r, g, b, k]:

    lut[r >> 3, g >> 3, b >> 3, 0]  ->  best tile for that colour

The live loop then costs one array lookup per patch, with no distance math.

Columns 1..K-1 are runners-up for --topk, so big flat areas don't repeat the
same flower. A runner-up is only kept when it is "almost as close"
(within --slack delta-E of the best). Otherwise it falls back to the best
tile, so randomness never trades away colour accuracy.
"""
import argparse
import time

import numpy as np

from mosaic_common import bgr_to_lab, nearest_k


def build_lut(means, levels=32, k=8, slack=6.0):
    v = (np.arange(levels) + 0.5) * (256 / levels)          # cell centres
    r, g, b = np.meshgrid(v, v, v, indexing="ij")           # order: [r, g, b]
    cells_bgr = np.stack([b, g, r], -1).reshape(-1, 3)
    idx, dist = nearest_k(bgr_to_lab(cells_bgr), means, k)
    far = dist > dist[:, :1] + slack
    idx = np.where(far, idx[:, :1], idx)
    dtype = np.uint16 if len(means) < 65536 else np.uint32
    return idx.reshape(levels, levels, levels, -1).astype(dtype), dist[:, 0]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tiles", default="tiles.npz")
    ap.add_argument("--out", default="lut.npy")
    ap.add_argument("--levels", type=int, default=32, help="quantization levels per channel")
    ap.add_argument("--k", type=int, default=8, help="candidates stored per cell (max --topk)")
    ap.add_argument("--slack", type=float, default=6.0,
                    help="runner-ups must be within this delta-E of the best")
    args = ap.parse_args()

    means = np.load(args.tiles)["means"]
    t0 = time.time()
    lut, best = build_lut(means, args.levels, args.k, args.slack)
    np.save(args.out, lut)

    alts = np.array([len(np.unique(c)) for c in lut.reshape(-1, lut.shape[-1])])
    print(f"Saved {args.out}: shape {lut.shape}, {time.time() - t0:.1f}s")
    print(f"  {len(np.unique(lut[..., 0]))}/{len(means)} tiles are someone's best match")
    print(f"  mean delta-E to best tile {best.mean():.1f} (median {np.median(best):.1f})")
    print(f"  near-equal choices per cell for --topk: avg {alts.mean():.1f}, "
          f"{100 * (alts > 1).mean():.0f}% of cells have more than one")


if __name__ == "__main__":
    main()
