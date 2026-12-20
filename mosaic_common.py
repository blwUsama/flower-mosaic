"""Small helpers shared by build_tiles.py, build_lut.py and mosaic_cam.py.

Colour convention: everything is OpenCV-style **BGR** uint8 (that is also what
picamera2's "RGB888" format delivers), so no channel swapping is needed at
runtime. Colour *distances* are measured in CIE Lab, where Euclidean distance
(delta-E) roughly matches how different two colours look to a human.
"""
import numpy as np
import cv2


def bgr_to_lab(bgr):
    """BGR values in 0..255 (any shape ending in 3) -> float32 Lab, same shape.

    OpenCV gives "real" Lab (L 0..100, a/b about -128..127) when it is fed
    float32 data scaled to 0..1.
    """
    bgr = np.asarray(bgr, dtype=np.float32)
    shape = bgr.shape
    flat = (bgr.reshape(-1, 1, 3) / 255.0).astype(np.float32)
    return cv2.cvtColor(flat, cv2.COLOR_BGR2Lab).reshape(shape)


def nearest_k(query_lab, means_lab, k=1, chunk=None):
    """For each query colour, the k nearest tile means (in Lab).

    Returns (indices int32 [n, k], distances float32 [n, k]), sorted nearest
    first. Uses |a-b|^2 = |a|^2 + |b|^2 - 2ab so the heavy lifting is a single
    matrix multiply per chunk; chunks keep memory bounded on a 4 GB Pi.
    """
    q = np.asarray(query_lab, dtype=np.float32).reshape(-1, 3)
    m = np.asarray(means_lab, dtype=np.float32)
    k = min(k, len(m))
    if chunk is None:                       # ~16M distances (64 MB) per chunk
        chunk = max(64, 16_000_000 // len(m))
    m2 = (m * m).sum(1)
    out_i = np.empty((len(q), k), np.int32)
    out_d = np.empty((len(q), k), np.float32)
    for s in range(0, len(q), chunk):
        a = q[s:s + chunk]
        d2 = (a * a).sum(1)[:, None] + m2[None, :] - 2.0 * (a @ m.T)
        np.maximum(d2, 0, out=d2)
        if k < len(m):
            part = np.argpartition(d2, k - 1, axis=1)[:, :k]
        else:
            part = np.broadcast_to(np.arange(len(m)), d2.shape).copy()
        pd = np.take_along_axis(d2, part, 1)
        order = np.argsort(pd, axis=1)
        out_i[s:s + len(a)] = np.take_along_axis(part, order, 1)
        out_d[s:s + len(a)] = np.sqrt(np.take_along_axis(pd, order, 1))
    return out_i, out_d


def resize_tiles(tiles, size):
    """Resize an (N, T, T, 3) tile stack to (N, size, size, 3)."""
    t = tiles.shape[1]
    if t == size:
        return tiles
    if t % size == 0:                       # integer shrink: block mean, one numpy op
        f = t // size
        blocks = tiles.reshape(len(tiles), size, f, size, f, 3).mean((2, 4), dtype=np.float32)
        return (blocks + 0.5).astype(np.uint8)
    interp = cv2.INTER_AREA if size < tiles.shape[1] else cv2.INTER_CUBIC
    return np.stack([cv2.resize(t, (size, size), interpolation=interp) for t in tiles])
