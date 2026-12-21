#!/usr/bin/env python3
"""Mosaic Cam v2: one entry point for building tile sets and running the mosaic.

    python3 mosaic.py build --set flowers --tile 16      # download if needed, build bank
    python3 mosaic.py image test.jpg --set flowers       # still image -> PNG
    python3 mosaic.py run --set flowers                  # live camera, fullscreen on the TV

v1 scripts (build_tiles.py / build_lut.py / mosaic_cam.py) still work as before;
this file reuses their pieces.
"""
import argparse
from collections import OrderedDict
import sys
import time
from pathlib import Path

import numpy as np
import cv2

import tilesets
from build_tiles import augment as recolor_variants, gap_stats, lab_means, load_photo
from mosaic_common import bgr_to_lab, nearest_k, resize_tiles
from mosaic_cam import BrowserSource, CvSource, MjpegHttpSource, MjpegSink, PiCamSource, TvSink, orient

BASE = 32          # source crops are cached at 32 px, then shrunk per tile size
LUT_LEVELS = 32


# ==========================================================================
# build
# ==========================================================================
def square_crop(img, frac=1.0):
    """Center square, optionally only the middle `frac` of it."""
    h, w = img.shape[:2]
    s = max(1, int(min(h, w) * frac))
    y, x = (h - s) // 2, (w - s) // 2
    return img[y:y + s, x:x + s]


BG_COLORS = {"black": (0, 0, 0), "white": (255, 255, 255)}
MIN_COVERAGE = 0.15     # skip transparent images that are less than 15% opaque


def composite(bgra, color):
    """Alpha-blend a BGRA image onto a solid background colour."""
    a = bgra[..., 3:4].astype(np.float32) / 255
    bg = np.array(color, np.float32)
    return (bgra[..., :3] * a + bg * (1 - a) + 0.5).astype(np.uint8)


def load_tile_images(path, cfg, bg):
    """One source image -> list of BGR crops (two for bg='both')."""
    if cfg.get("alpha"):
        img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None:
            return []
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if img.shape[2] == 4:
            # emoji: skip near-empty glyphs; blocks: skip see-through items/plants
            if (img[..., 3] > 127).mean() < cfg.get("min_opaque", MIN_COVERAGE):
                return []
            bgs = ["black", "white"] if bg == "both" else [bg]
            return [square_crop(composite(img, BG_COLORS[b]), cfg["crop"]) for b in bgs]
        img = img[..., :3]
    else:
        img = load_photo(path)
    if img is None or min(img.shape[:2]) < 8:
        return []
    return [square_crop(img, cfg["crop"])]


def base_tiles(name, bg):
    """32 px crops of every raw image, cached in tilesets/<name>/base_<bg>.npz.
    Decoding thousands of photos is the slow part of a build, so it's done
    once and shared by every tile size / grid."""
    cfg = tilesets.SETS[name]
    paths = tilesets.list_images(tilesets.ensure_raw(name))
    cache = tilesets.ROOT / name / f"base_{bg}.npz"
    if cache.exists():
        data = np.load(cache)
        if int(data["n_files"]) == len(paths):
            return data["tiles"]
    print(f"[{name}] cropping {len(paths)} images to {BASE}px ...")
    tiles = []
    for i, p in enumerate(paths, 1):
        for crop in load_tile_images(p, cfg, bg):
            # pixel art (16 px blocks) is scaled up with hard edges, photos smoothly
            tiles.append(cv2.resize(crop, (BASE, BASE), interpolation=cv2.INTER_NEAREST
                                    if cfg.get("pixel") else cv2.INTER_AREA))
        if i % 1000 == 0:
            print(f"  {i}/{len(paths)}")
    if not tiles:
        sys.exit(f"No usable images for set '{name}'")
    tiles = np.stack(tiles)
    np.savez(cache, tiles=tiles, n_files=len(paths))
    return tiles


def subsample(tiles, n, seed=0):
    if len(tiles) <= n:
        return tiles
    keep = np.sort(np.random.default_rng(seed).choice(len(tiles), n, replace=False))
    return tiles[keep]


def geometric_copies(tiles, mode):
    """mirror: + left-right mirror (x2).  rotate: all 4 rotations, each also
    mirrored (x8). The mean colour stays the same, but the grid descriptor
    changes, so one image covers edges in several directions."""
    out = [tiles, tiles[:, :, ::-1]]
    if mode == "rotate":
        for k in (1, 2, 3):
            r = np.rot90(tiles, k, axes=(1, 2))
            out += [r, r[:, :, ::-1]]
    return np.ascontiguousarray(np.concatenate(out))


def grid_lab(img, rows, cols, G):
    """An image of rows x cols patches -> one G*G*3 Lab descriptor per patch.

    Area-shrinking the whole image to (cols*G, rows*G) averages each patch
    down to G x G cells in one call; Lab is converted once; reshape+transpose
    groups the cells by patch. The camera frames and the tiles both go
    through this function, so their descriptors are directly comparable.
    """
    small = cv2.resize(img, (cols * G, rows * G), interpolation=cv2.INTER_AREA)
    lab = bgr_to_lab(small)
    return lab.reshape(rows, G, cols, G, 3).transpose(0, 2, 1, 3, 4).reshape(rows * cols, G * G * 3)


def grid_descriptors(tiles, grid, sheet_cols=128, sheet_rows=64):
    """Per-tile descriptor: G x G grid of Lab colours (grid 1 = mean colour, v1).
    Tiles are laid out as big sheets so grid_lab() treats them exactly like
    patches of a camera frame."""
    n, T = len(tiles), tiles.shape[1]
    per_sheet = sheet_cols * sheet_rows
    out = np.empty((n, grid * grid * 3), np.float32)
    for s in range(0, n, per_sheet):
        chunk = tiles[s:s + per_sheet]
        rows = -(-len(chunk) // sheet_cols)
        pad = np.zeros((rows * sheet_cols - len(chunk), T, T, 3), np.uint8)
        sheet = (np.concatenate([chunk, pad]).reshape(rows, sheet_cols, T, T, 3)
                 .transpose(0, 2, 1, 3, 4).reshape(rows * T, sheet_cols * T, 3))
        out[s:s + len(chunk)] = grid_lab(sheet, rows, sheet_cols, grid)[:len(chunk)]
    return out


def build_lut(means, k):
    """32^3 RGB cells -> the K tiles with the closest mean colour (the
    shortlist). Indexed lut[r, g, b, :]."""
    v = (np.arange(LUT_LEVELS) + 0.5) * (256 / LUT_LEVELS)
    r, g, b = np.meshgrid(v, v, v, indexing="ij")
    cells = bgr_to_lab(np.stack([b, g, r], -1).reshape(-1, 3))
    idx, _ = nearest_k(cells, means, k)
    dtype = np.uint16 if len(means) < 65536 else np.uint32
    return idx.reshape(LUT_LEVELS, LUT_LEVELS, LUT_LEVELS, -1).astype(dtype)


def cmd_build(args):
    for name in args.set:
        cfg = tilesets.SETS[name] if name in tilesets.SETS else sys.exit(f"Unknown set {name}")
        recolor = cfg["recolor"] if args.recolor is None else args.recolor
        base = base_tiles(name, args.bg)
        for tile in args.tile:
            t0 = time.time()
            tiles = resize_tiles(base, tile)
            if recolor:
                tiles = recolor_variants(tiles)
            mode = args.augment
            if mode == "auto":     # rotated emoji look odd: mirror only
                mode = "rotate" if cfg["rotate"] else "mirror"
            factor = {"none": 1, "mirror": 2, "rotate": 8}[mode]
            tiles = subsample(tiles, args.max_tiles // factor)   # cap first: bounded memory
            if factor > 1:
                tiles = geometric_copies(tiles, mode)
            means = lab_means(tiles)
            lut = build_lut(means, args.k)
            med, gap = gap_stats(means)
            for grid in args.grid:
                desc = grid_descriptors(tiles, grid)
                out = tilesets.bank_path(name, tile, grid)
                np.savez(out, tiles=tiles, means=means, desc=desc, lut=lut, tile=tile, grid=grid)
                print(f"[{name}] {out.name}: {len(tiles)} tiles"
                      f"{' (with hue/dark/grey variants)' if recolor else ''}, "
                      f"colour coverage median dE {med:.1f}, {gap:.0f}% gap, "
                      f"{time.time() - t0:.0f}s")


# ==========================================================================
# matching / rendering
# ==========================================================================
class Bank:
    """One built tile set at one tile size."""

    def __init__(self, path):
        d = np.load(path)
        self.name = Path(path).parent.name
        self.tiles = np.ascontiguousarray(d["tiles"])
        self.means = d["means"]
        self.desc = d["desc"]
        self.lut = d["lut"]
        self.T, self.G = int(d["tile"]), int(d["grid"])
        self.tile_bgr = self.tiles.reshape(len(self.tiles), -1, 3).mean(1).astype(np.float32)
        self._weighted = {}

    def weigh(self, desc, w):
        """[sqrt(w/G^2) * grid cells, sqrt(1-w) * mean colour] (see Renderer.match)."""
        G2 = self.G * self.G
        w = w if self.G > 1 else 0.0
        mean = desc.reshape(len(desc), G2, 3).mean(1)
        return np.hstack([np.sqrt(w / G2) * desc, np.sqrt(1 - w) * mean]).astype(np.float32)

    def weighted(self, w):
        """Tile vectors and their squared norms for edge weight w (cached)."""
        w = round(float(w), 3)
        if w not in self._weighted:
            A = self.weigh(self.desc, w)
            self._weighted[w] = (A, (A * A).sum(1))
        return self._weighted[w]


class Renderer:
    STAGES = ("descriptors", "match", "compose")

    def __init__(self, edge_weight=0.7, k=32, blend=0.0, correct=0.0, match_every=1):
        self.edge_weight, self.k = edge_weight, k
        self.match_every, self.frame_no = max(1, match_every), 0
        self._last_key = self._last_idx = None
        self.blend, self.correct = blend, correct
        self.qtab = (np.arange(256) * LUT_LEVELS // 256).astype(np.intp)
        self.times = dict.fromkeys(self.STAGES, 0.0)

    def render(self, frame, bank):
        T = bank.T
        rows, cols = frame.shape[0] // T, frame.shape[1] // T
        frame = frame[:rows * T, :cols * T]
        t0 = time.perf_counter()
        small, pdesc = self.describe(frame, rows, cols, bank.G)
        t1 = time.perf_counter()
        # --match-every N: reuse the previous tile choice for N-1 frames
        # (colour correction/blend still follow every frame)
        key = (id(bank), small.shape, self.edge_weight, self.k)
        self.frame_no += 1
        if key == self._last_key and self.frame_no % self.match_every:
            idx = self._last_idx
        else:
            idx = self.match(bank, small, pdesc)
            self._last_key, self._last_idx = key, idx
        t2 = time.perf_counter()
        out = self.compose(bank, idx, small)
        t3 = time.perf_counter()
        for k, dt in zip(self.STAGES, (t1 - t0, t2 - t1, t3 - t2)):
            self.times[k] += dt
        return out

    def match(self, bank, small, pdesc):
        """Two-stage match.
        1. shortlist: the LUT cell of the patch's mean colour -> K candidate tiles
        2. refine: score = w * shape + (1 - w) * colour, over all patches at once
             shape  = squared distance of the G x G Lab grids (per cell)
             colour = squared distance of the mean Lab colours
        edge_weight 0 picks purely by colour; K 1 is exactly v1."""
        rows, cols = small.shape[:2]
        P = rows * cols
        q = self.qtab[small]
        k = max(1, min(self.k, bank.lut.shape[-1]))
        cand = bank.lut[q[..., 2], q[..., 1], q[..., 0], :k].reshape(P, k).astype(np.intp)
        if k == 1:
            return cand.reshape(rows, cols)
        # Both terms are squared distances, so they fold into ONE vector per
        # tile: a = [sqrt(w/G^2) * grid, sqrt(1-w) * mean]. Then
        # score = |a_t|^2 - 2 a_t . a_p  (+ a constant per patch): one gather
        # and one batched dot product, ~2.4x faster than two distance passes.
        A, An = bank.weighted(self.edge_weight)
        ap = bank.weigh(pdesc, self.edge_weight)
        score = An[cand] - 2 * np.einsum("pkd,pd->pk", A[cand], ap)
        return cand[np.arange(P), score.argmin(1)].reshape(rows, cols)

    @staticmethod
    def describe(frame, rows, cols, G):
        """Patch mean colours (BGR uint8, for the LUT) and patch descriptors
        (rows*cols x G*G*3 Lab, same as the tiles'). Two resizes, no loops."""
        if G == 1:
            small = cv2.resize(frame, (cols, rows), interpolation=cv2.INTER_AREA)
            return small, bgr_to_lab(small).reshape(rows * cols, 3)
        small_g = cv2.resize(frame, (cols * G, rows * G), interpolation=cv2.INTER_AREA)
        small = cv2.resize(small_g, (cols, rows), interpolation=cv2.INTER_AREA)  # exact: integer factor G
        pdesc = (bgr_to_lab(small_g).reshape(rows, G, cols, G, 3)
                 .transpose(0, 2, 1, 3, 4).reshape(rows * cols, G * G * 3))
        return small, pdesc

    def compose(self, bank, idx, small):
        T = bank.T
        rows, cols = idx.shape
        out = bank.tiles[idx].transpose(0, 2, 1, 3, 4).reshape(rows * T, cols * T, 3)
        size = (cols * T, rows * T)
        if self.correct > 0:      # shift tiles toward the patch colour, keep texture
            shift = (small - bank.tile_bgr[idx]) * self.correct
            up = lambda a: cv2.resize(np.clip(a, 0, 255).astype(np.uint8), size,
                                      interpolation=cv2.INTER_NEAREST)
            out = cv2.subtract(cv2.add(out, up(shift)), up(-shift))
        if self.blend > 0:
            true = cv2.resize(small, size, interpolation=cv2.INTER_NEAREST)
            out = cv2.addWeighted(out, 1 - self.blend, true, self.blend, 0)
        return out


def load_bank(args, name=None):
    path = tilesets.bank_path(name or args.set, args.tile, args.grid)
    if not path.exists():
        sys.exit(f"{path} not built yet: python3 mosaic.py build --set {name or args.set} "
                 f"--tile {args.tile} --grid {args.grid}")
    return Bank(path)


# ==========================================================================
# image / run
# ==========================================================================
def cmd_image(args):
    img = cv2.imdecode(np.fromfile(args.image, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"Can't read {args.image}")
    img = orient(img, args.rotate, args.hflip)
    bank = load_bank(args)
    stem = Path(args.image).with_suffix("")
    tag = f"{stem}_{bank.name}_t{bank.T}_g{bank.G}"
    weights = [0.0, args.edge_weight] if args.compare else [args.edge_weight]
    outs = []
    for w in weights:
        r = Renderer(w, args.k, args.blend, args.correct)
        t0 = time.perf_counter()
        out = r.render(img, bank)
        dt = time.perf_counter() - t0
        dest = args.out if args.out and not args.compare else f"{tag}_e{w:g}.png"
        cv2.imwrite(str(dest), out)
        outs.append(out)
        print(f"edge-weight {w:g}: {out.shape[1]}x{out.shape[0]} in {dt * 1000:.0f} ms  "
              + "  ".join(f"{k} {v * 1000:.1f}" for k, v in r.times.items()) + f"  -> {dest}")
    if args.compare:     # original | edges off | edges on
        h, w_ = outs[0].shape[:2]
        side = np.hstack([img[:h, :w_]] + outs)
        dest = f"{tag}_compare.png"
        cv2.imwrite(dest, side)
        print(f"side by side (original | edges off | edges on) -> {dest}")


def open_source(args):
    size = tuple(int(v) for v in args.res.lower().split("x"))
    if args.source == "picam":
        return PiCamSource(size, args.rotate, args.hflip)
    if args.source.startswith(("http://", "https://")):     # e.g. IP Webcam on Android
        return MjpegHttpSource(args.source, size, args.rotate, args.hflip)
    return CvSource(args.source, size, args.rotate, args.hflip)


def open_sink(args):
    if args.display == "tv":
        return TvSink(fullscreen=not args.windowed)
    if args.display == "stream":
        return MjpegSink(args.port, args.quality)
    return None


class TerminalKeys:
    """Single key presses from the SSH terminal, without Enter (cbreak mode;
    Ctrl+C still works). The same keys work in the TV window."""

    def __init__(self):
        self.fd = None
        if not sys.stdin.isatty():
            return
        if sys.platform == "win32":
            self.fd = "win"
            return
        import termios
        import tty
        self.fd = sys.stdin.fileno()
        self.saved = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)

    def read(self):
        if self.fd is None:
            return ""
        if self.fd == "win":
            import msvcrt
            keys = ""
            while msvcrt.kbhit():
                keys += msvcrt.getwch()
            return keys
        import os
        import select
        if select.select([self.fd], [], [], 0)[0]:
            return os.read(self.fd, 32).decode(errors="ignore")
        return ""

    def close(self):
        if self.fd not in (None, "win"):
            import termios
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.saved)


class Live:
    """Live state + key handling. All built banks for the chosen grid are
    preloaded so switching set / tile size is instant."""

    HELP = ("keys: 1 flowers 2 creepy 3 minecraft 4 glass 5 deepsea 6 space 7 eyes 8 neon 9 bugs "
            "0 paintings  , . previous/next deck | e edges  +/- tile size  z/x zoom in/out  i j k l pan  "
            "[ ] resolution (or mouse wheel + drag)  b blend  s snapshot  q quit")
    SIZES = (320, 480, 640, 960, 1280, 1920, 2560)   # output long side: [ ] step, r cycles
    ZOOM_MIN_TILE = 32      # zoomed views use tiles at least this big (sharper)

    def __init__(self, args):
        self.args = args
        # Banks load on first use and only the last --cache of them stay in
        # memory: quick start-up and little RAM (phones, the 4 GB Pi), at the
        # cost of a short pause the first time you switch to a deck.
        self.paths, self.cache = {}, OrderedDict()
        for name in tilesets.ORDER + [n for n in tilesets.SETS if n not in tilesets.ORDER]:
            for path in sorted((tilesets.ROOT / name).glob(f"tiles_*_g{args.grid}.npz")):
                self.paths[name, int(path.stem.split("_")[1])] = path
        if not self.paths:
            sys.exit(f"No tile banks with grid {args.grid} built yet: "
                     f"python3 mosaic.py build --set {args.set} --grid {args.grid}")
        decks = {}
        for n, t in self.paths:
            decks.setdefault(n, []).append(t)
        print("Decks: " + ", ".join(f"{n} {'/'.join(map(str, sorted(ts)))}px" for n, ts in decks.items()))
        self.set = args.set if args.set in decks else next(iter(decks))
        self.tile = self.nearest_tile(args.tile)
        self.edge_on_weight = args.edge_weight or 0.7
        self.blend_on = args.blend or 0.4
        self.r = Renderer(args.edge_weight, args.k, args.blend, args.correct, args.match_every)
        self.osd, self.osd_until = "", 0.0
        self.zoom, self.cx, self.cy = 1, 0.5, 0.5     # zoom factor, view centre (0..1)
        self.origin, self.frame_wh = (0, 0), (1, 1)
        self.drag = None
        self.long, self.cam_wh = None, (1, 1)          # output long side; None = camera's

    # ---------------- zoom ----------------
    def zoom_bank(self):
        """The sharpest tiles for the current set: a 32 px bank if one was
        built (loaded the first time you zoom), else the current bank."""
        sizes = [t for t in self.sizes() if t >= self.ZOOM_MIN_TILE]
        if not sizes:
            return self.bank
        return self.load((self.set, sizes[0]))

    def load(self, key):
        """The bank for (set, tile size), loading it and dropping the least
        recently used one if more than --cache are in memory."""
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        while len(self.cache) >= max(1, self.args.cache):
            self.cache.popitem(last=False)
            self.r._last_key = None                    # never reuse a match from a dropped bank
        t = time.perf_counter()
        self.cache[key] = Bank(self.paths[key])
        print(f"loaded {key[0]} {key[1]}px ({len(self.cache[key].tiles)} tiles) "
              f"in {time.perf_counter() - t:.1f}s", flush=True)
        return self.cache[key]

    def want_long(self):
        """Long side of camera frame the mosaic can actually use: twice the
        descriptor resolution (cols * G, times the zoom). The phone page scales
        its uploads to this, so it doesn't encode and send pixels we'd throw away."""
        T = self.zoom_bank().T if self.zoom > 1 else self.tile
        long = self.long or max(self.cam_wh)
        return int(np.clip(2 * long / T * self.args.grid * self.zoom, 160, 1280))

    def view(self, frame):
        """Normal view: (frame, bank). Zoomed by Z: crop 1/Z of the frame
        around the view centre, scale it back up, and mosaic that with the
        sharper tiles. Each tile then covers bank.T / Z camera pixels: at 2x
        with 32 px tiles that's 16 px, the same grid as the normal view."""
        self.cam_wh = frame.shape[1::-1]
        if self.long and max(self.cam_wh) != self.long:     # [ ] r: output resolution
            s = self.long / max(self.cam_wh)
            frame = cv2.resize(frame, (int(round(self.cam_wh[0] * s)), int(round(self.cam_wh[1] * s))),
                               interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        H, W = frame.shape[:2]
        self.frame_wh = (W, H)
        if self.zoom == 1:
            self.origin = (0, 0)
            return frame, self.bank
        bank, Z = self.zoom_bank(), self.zoom
        zw, zh = int(round(W / Z)), int(round(H / Z))
        step = max(1, int(bank.T / Z))                # keep the tile grid aligned
        x0 = int(np.clip(self.cx * W - zw / 2, 0, W - zw)) // step * step
        y0 = int(np.clip(self.cy * H - zh / 2, 0, H - zh)) // step * step
        self.origin = (x0, y0)
        crop = frame[y0:y0 + zh, x0:x0 + zw]
        return cv2.resize(crop, (W, H), interpolation=cv2.INTER_LINEAR), bank

    def set_zoom(self, z, at=None):
        """Zoom to z, keeping the camera point under `at` (output px) still."""
        z = int(np.clip(z, 1, 8))
        W, H = self.frame_wh
        if at is not None:
            px = self.origin[0] + at[0] / self.zoom          # camera point under cursor
            py = self.origin[1] + at[1] / self.zoom
            self.cx = (px - at[0] / z + W / z / 2) / W
            self.cy = (py - at[1] / z + H / z / 2) / H
        self.zoom = z
        if z == 1:
            self.cx, self.cy = 0.5, 0.5
        self.say(f"zoom {z}x" + ("" if z == 1 else "  (drag or i j k l to pan, x to zoom out)"))

    def mouse(self, events):
        for kind, x, y, d in events:
            if kind == "wheel":
                self.set_zoom(self.zoom * 2 if d > 0 else self.zoom // 2, at=(x, y))
            elif kind == "down":
                self.drag = (x, y, self.cx, self.cy)
            elif kind == "drag" and self.drag and self.zoom > 1:
                x0, y0, cx0, cy0 = self.drag
                W, H = self.frame_wh
                self.cx = cx0 - (x - x0) / self.zoom / W
                self.cy = cy0 - (y - y0) / self.zoom / H

    @property
    def bank(self):
        return self.load((self.set, self.tile))

    def sizes(self, name=None):
        name = name or self.set
        return sorted(t for n, t in self.paths if n == name)

    def decks(self):
        """Built decks in live order (ORDER first, then anything else built)."""
        names = list(dict.fromkeys(n for n, _ in self.paths))
        return sorted(names, key=lambda n: tilesets.ORDER.index(n) if n in tilesets.ORDER else 99)

    def switch(self, name):
        self.set = name
        self.tile = self.nearest_tile(self.tile)
        self.say(f"deck: {name}")

    def nearest_tile(self, want):
        return min(self.sizes(), key=lambda t: abs(t - want))

    def status(self):
        r = self.r
        return (f"{self.set} {self.tile}px  edges {'on' if r.edge_weight > 0 else 'off'}"
                f"  blend {r.blend:g}" + (f"  zoom {self.zoom}x" if self.zoom > 1 else ""))

    def say(self, msg):
        print(msg, flush=True)
        self.osd, self.osd_until = msg, time.perf_counter() + 2.5

    def handle(self, key, frame, out):
        """Returns False to quit."""
        r = self.r
        if key in ("q", "\x1b"):
            return False
        if key in "1234567890":
            name = tilesets.ORDER[(int(key) - 1) % 10]
            if name == "minecraft" and not self.sizes(name):
                name = "blocks"                 # free look-alike until minecraft is built
            if not self.sizes(name):
                self.say(f"set '{name}' not built (yet): python3 mosaic.py build --set {name} "
                         f"--grid {self.args.grid}")
                return True
            self.switch(name)
        elif key in ",.<>":                     # previous / next built deck
            decks = self.decks()
            i = decks.index(self.set) if self.set in decks else 0
            self.switch(decks[(i + (1 if key in ".>" else -1)) % len(decks)])
        elif key == "e":
            r.edge_weight = 0.0 if r.edge_weight > 0 else self.edge_on_weight
        elif key in "+=-_":
            sizes = self.sizes()
            i = sizes.index(self.tile) + (1 if key in "+=" else -1)
            if not 0 <= i < len(sizes):
                self.say(f"built tile sizes for {self.set}: {sizes}")
                return True
            self.tile = sizes[i]
        elif key in "zx":
            self.set_zoom(self.zoom * 2 if key == "z" else self.zoom // 2)
            return True
        elif key in "ijkl":
            d = 0.15 / self.zoom
            self.cx += {"j": -d, "l": d}.get(key, 0)
            self.cy += {"i": -d, "k": d}.get(key, 0)
            self.cx, self.cy = float(np.clip(self.cx, 0, 1)), float(np.clip(self.cy, 0, 1))
            return True
        elif key in "r[]":
            cur = self.long or max(self.cam_wh)
            i = min(range(len(self.SIZES)), key=lambda j: abs(self.SIZES[j] - cur))
            i = {"]": min(i + 1, len(self.SIZES) - 1), "[": max(i - 1, 0)}.get(key, (i + 1) % len(self.SIZES))
            self.long = self.SIZES[i]
            W, H = self.cam_wh
            s = self.long / max(W, H)
            self.say(f"resolution {int(round(W * s))}x{int(round(H * s))}")
            return True
        elif key == "b":
            r.blend = 0.0 if r.blend > 0 else self.blend_on
        elif key == "s":
            folder = Path(__file__).resolve().parent / "snapshots"
            folder.mkdir(exist_ok=True)
            stem = folder / time.strftime(f"%Y%m%d_%H%M%S_{self.set}_t{self.tile}")
            cv2.imwrite(f"{stem}.png", out)
            cv2.imwrite(f"{stem}_camera.jpg", frame)
            self.say(f"snapshot -> {stem}.png")
            return True
        else:
            return True
        self.say(self.status())
        return True

    def overlay(self, out):
        """Show the last status message on screen for a moment."""
        if time.perf_counter() > self.osd_until:
            return out
        out = out.copy()
        for color, thick in (((0, 0, 0), 5), ((255, 255, 255), 2)):
            cv2.putText(out, self.osd, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, thick)
        return out


def cmd_run(args):
    live = Live(args)
    if args.source == "browser":            # phone camera through the Chrome page
        args.display = "stream"
        sink = open_sink(args)
        src = BrowserSource(sink, tuple(int(v) for v in args.res.lower().split("x")),
                            args.rotate, args.hflip)
    else:
        src, sink = open_source(args), open_sink(args)
    keys = TerminalKeys()
    print(f"Live: {live.status()}, grid {args.grid}. {Live.HELP}")
    frames, t_rep = 0, time.perf_counter()
    t_cap = t_disp = 0.0
    try:
        while True:
            t0 = time.perf_counter()
            frame = src.read()
            if frame is None:
                break
            t1 = time.perf_counter()
            t_cap += t1 - t0
            view, bank = live.view(frame)
            if sink is not None and hasattr(sink, "want"):
                sink.want = live.want_long()         # phone page: upload size to send
            out = live.r.render(view, bank)
            if sink and getattr(sink, "mouse_events", None):
                events = sink.mouse_events[:]          # the web page adds from another thread
                del sink.mouse_events[:len(events)]
                live.mouse(events)
            pressed = keys.read()
            while sink and getattr(sink, "web_keys", None):
                pressed += sink.web_keys.pop(0)
            if sink and getattr(sink, "last_key", None) is not None:
                pressed += chr(sink.last_key)
                sink.last_key = None
            if not all(live.handle(k, frame, out) for k in pressed):
                break
            t2 = time.perf_counter()
            if sink and not sink.show(live.overlay(out)):
                break
            t_disp += time.perf_counter() - t2
            frames += 1
            now = time.perf_counter()
            if now - t_rep >= args.stats_every:
                # ms per frame for each stage. 'capture' includes waiting for
                # the camera's next frame, so a big capture with small
                # everything-else means the camera frame rate is the limit.
                ms = lambda v: f"{1000 * v / frames:5.1f}"
                parts = [("capture", t_cap)] + list(live.r.times.items()) + [("display", t_disp)]
                print(f"{frames / (now - t_rep):5.1f} fps | ms/frame: "
                      + "  ".join(f"{name} {ms(v)}" for name, v in parts), flush=True)
                frames, t_rep, t_cap, t_disp = 0, now, 0.0, 0.0
                live.r.times = dict.fromkeys(Renderer.STAGES, 0.0)
    except KeyboardInterrupt:
        pass
    finally:
        keys.close()
        src.close()
        if sink:
            sink.close()


# ==========================================================================
# CLI
# ==========================================================================
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="download (if needed) and build tile banks")
    b.add_argument("--set", nargs="+", default=["flowers"], help=f"one or more of {list(tilesets.SETS)}")
    b.add_argument("--tile", type=int, nargs="+", default=[16], help="tile sizes, e.g. 8 16 32")
    b.add_argument("--grid", type=int, nargs="+", default=[2], choices=(1, 2, 3),
                   help="descriptor grid G (1 = mean colour only, v1); several allowed")
    b.add_argument("--k", type=int, default=32, help="shortlist size stored in the LUT")
    b.add_argument("--max-tiles", type=int, default=100000, help="cap on tiles per bank")
    b.add_argument("--recolor", action=argparse.BooleanOptionalAction, default=None,
                   help="add hue-rotated/dark/grey variants (default: per set)")
    b.add_argument("--augment", nargs="?", const="auto", default="none",
                   choices=("none", "auto", "mirror", "rotate"),
                   help="add mirrored/rotated copies. Bare --augment: rotate+mirror, "
                        "emoji mirror only; '--augment rotate' forces rotations for emoji too")
    b.add_argument("--bg", default="black", choices=("black", "white", "both"),
                   help="background for transparent images (emoji); 'both' keeps both "
                        "versions so each patch can pick its background")

    def render_flags(p):
        p.add_argument("--set", default="flowers")
        p.add_argument("--tile", type=int, default=16)
        p.add_argument("--grid", type=int, default=2, choices=(1, 2, 3))
        p.add_argument("--edge-weight", type=float, default=0.7,
                       help="0..1, how much shape counts vs plain colour (0 = colour only)")
        p.add_argument("--k", type=int, default=32, help="shortlist size (lower = faster)")
        p.add_argument("--blend", type=float, default=0.0)
        p.add_argument("--correct", type=float, default=0.0)
        p.add_argument("--rotate", type=int, default=0, choices=(0, 90, 180, 270))
        p.add_argument("--hflip", action="store_true")

    i = sub.add_parser("image", help="mosaic a still image")
    i.add_argument("image")
    i.add_argument("--out")
    i.add_argument("--compare", action="store_true",
                   help="also render with edges off and save a side-by-side")
    render_flags(i)

    r = sub.add_parser("run", help="live camera mosaic")
    render_flags(r)
    r.add_argument("--res", default="1280x960")
    r.add_argument("--source", default="picam")
    r.add_argument("--display", default="tv", choices=("tv", "stream", "none"))
    r.add_argument("--windowed", action="store_true")
    r.add_argument("--port", type=int, default=8080)
    r.add_argument("--quality", type=int, default=80)
    r.add_argument("--cache", type=int, default=4, help="tile banks kept in memory (lower = less RAM)")
    r.add_argument("--stats-every", type=float, default=3.0, help="seconds between timing lines")
    r.add_argument("--match-every", type=int, default=1,
                   help="re-match tiles only every N frames (speed fallback)")

    args = ap.parse_args(argv)
    if getattr(args, "display", None) == "none":
        args.display = None
    {"build": cmd_build, "image": cmd_image, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()
