"""Named tile sets: where their source images live and how to fetch them.

Layout (raw images are gitignored):
    tilesets/<name>/raw/                     source images
    tilesets/<name>/base_<bg>.npz            32 px square crops (cache, rebuilt if raw changes)
    tilesets/<name>/tiles_<tile>_g<grid>.npz built tile bank: tiles, Lab means,
                                             grid descriptors, colour LUT
"""
import io
import os
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(os.environ.get("MOSAIC_TILESETS") or Path(__file__).resolve().parent / "tilesets")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

SETS = {
    "flowers": dict(
        url="https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz",
        fmt="tgz", size="~230 MB",
        licence="CC-BY 2.0, photographers credited in raw/flower_photos/LICENSE.txt",
        crop=1.0, recolor=True, rotate=True),
    "emoji": dict(
        url="https://github.com/hfg-gmuend/openmoji/releases/latest/download/openmoji-72x72-color.zip",
        fmt="zip", size="~8 MB",
        licence="OpenMoji, CC BY-SA 4.0 ('All emojis designed by OpenMoji')",
        crop=1.0, recolor=False, rotate=False, alpha=True),
    "textures": dict(
        url="https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz",
        fmt="tgz", size="~625 MB",
        licence="DTD (Cimpoi et al. CVPR 2014): 'made available ... for research purposes'",
        crop=0.5, recolor=True, rotate=True),   # crop: keep texture detail visible
    "mine": dict(url=None, licence="your own photos", crop=1.0, recolor=True, rotate=True),
}
ORDER = ["flowers", "emoji", "textures", "mine"]   # keys 1/2/3/4 in the live view


def raw_dir(name):
    return ROOT / name / "raw"


def bank_path(name, tile, grid):
    return ROOT / name / f"tiles_{tile}_g{grid}.npz"


def list_images(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def ensure_raw(name):
    """Make sure tilesets/<name>/raw has images, downloading if needed."""
    if name not in SETS:
        sys.exit(f"Unknown set '{name}'. Known: {', '.join(SETS)}")
    cfg, raw = SETS[name], raw_dir(name)
    done = raw / ".complete"          # written after a full download
    if list_images(raw) and (done.exists() or not cfg["url"]):
        return raw
    raw.mkdir(parents=True, exist_ok=True)
    legacy = Path(__file__).resolve().parent / "tiles_raw" / "flower_photos"
    if name == "flowers" and legacy.is_dir():          # reuse the v1 download
        legacy.rename(raw / "flower_photos")
        done.touch()
        print(f"Moved v1 photos {legacy} -> {raw / 'flower_photos'}")
        return raw
    if not cfg["url"]:
        sys.exit(f"Put your photos in {raw}/ and run build again.")
    print(f"Downloading set '{name}' ({cfg['size']}) - licence: {cfg['licence']}")
    if list_images(raw):
        print("Previous download was interrupted, starting it again.")
    fetch(cfg["url"], cfg["fmt"], raw)
    done.touch()
    return raw


# --------------------------------------------------------------------------
# Downloading: streamed straight into raw/, no archive kept on disk
# --------------------------------------------------------------------------
class _Progress(io.RawIOBase):
    def __init__(self, f, total):
        self.f, self.total, self.done, self.next = f, total, 0, 0

    def readable(self):
        return True

    def readinto(self, b):
        n = self.f.readinto(b)
        self.done += n
        if self.done >= self.next:
            tot = f" / {self.total / 1e6:.0f}" if self.total else ""
            print(f"\r  {self.done / 1e6:6.1f}{tot} MB", end="", flush=True)
            self.next = self.done + 5_000_000
        return n


def _safe_target(dest, member_name):
    parts = PurePosixPath(member_name).parts
    if not parts or parts[0] in ("/", "\\") or ".." in parts:
        return None
    return dest.joinpath(*parts)


def _wanted(name):
    s = PurePosixPath(name).suffix.lower()
    return s in IMAGE_EXTS or PurePosixPath(name).name.upper().startswith("LICENSE")


def fetch(url, fmt, dest, max_files=None):
    dest.mkdir(parents=True, exist_ok=True)
    count = 0
    with urllib.request.urlopen(url) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        stream = io.BufferedReader(_Progress(resp, total), 1 << 20)
        if fmt == "tgz":
            with tarfile.open(fileobj=stream, mode="r|gz") as tar:
                for m in tar:
                    if not m.isfile() or not _wanted(m.name):
                        continue
                    target = _safe_target(dest, m.name)
                    if target is None:
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(tar.extractfile(m).read())
                    count += 1
                    if max_files and count >= max_files:
                        break
        elif fmt == "zip":
            with zipfile.ZipFile(io.BytesIO(stream.read())) as z:
                for info in z.infolist():
                    if info.is_dir() or not _wanted(info.filename):
                        continue
                    target = _safe_target(dest, info.filename)
                    if target is None:
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(z.read(info))
                    count += 1
                    if max_files and count >= max_files:
                        break
    print(f"\n  {count} files -> {dest}")
