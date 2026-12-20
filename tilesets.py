"""Named tile sets: where their source images live and how to fetch them.

Layout (raw images are gitignored):
    tilesets/<name>/raw/                     source images (+ CREDITS.tsv for Commons decks)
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

def commons(*queries, per_query=300):
    return dict(key="commons", kind="commons", queries=list(queries), per_query=per_query,
                size=f"~{len(queries) * per_query} small thumbnails")


COMMONS_LICENCE = "free licences (CC BY / CC BY-SA / public domain), per file in raw/CREDITS.tsv"

SETS = {
    "flowers": dict(
        sources=[dict(key="main", kind="tgz", size="~230 MB",
                      url="https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"),
                 dict(key="oxford102", kind="tgz", size="~345 MB",
                      url="https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz")],
        licence="TF flower_photos: CC-BY 2.0 (raw/flower_photos/LICENSE.txt); "
                "Oxford 102: no licence stated, research/personal use",
        crop=1.0, recolor=True, rotate=True),
    "creepy": dict(
        sources=[commons("vintage halloween costume", "antique doll", "porcelain doll", "doll head",
                         "mannequin", "gas mask", "carnival mask", "venetian mask", "scarecrow",
                         "ventriloquist dummy", "abandoned asylum", "taxidermy", "marionette",
                         "plague doctor mask")],
        licence=COMMONS_LICENCE, crop=1.0, recolor=True, rotate=True),
    "puzzle": dict(
        sources=[dict(key="pieces", kind="puzzle", from_set="flowers", n=8000, size="generated")],
        licence="jigsaw pieces cut from the flowers deck (same licences)",
        crop=1.0, recolor=True, rotate=True),
    "textures": dict(
        sources=[dict(key="main", kind="tgz", size="~625 MB",
                      url="https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz")],
        licence="DTD (Cimpoi et al. CVPR 2014): 'made available ... for research purposes'",
        crop=0.5, recolor=True, rotate=True),   # crop: keep texture detail visible
    "paintings": dict(
        sources=[commons("oil painting portrait", "portrait painting 17th century", "landscape painting",
                         "still life painting", "genre painting", "history painting", "ukiyo-e",
                         "impressionist painting", "expressionist painting", "illuminated manuscript",
                         "fresco", "symbolist painting")],
        licence=COMMONS_LICENCE, crop=1.0, recolor=True, rotate=True),
    "glass": dict(
        sources=[commons("stained glass window", "stained glass detail", "stained glass panel",
                         "rose window", "Tiffany glass", "stained glass saint", "leaded glass",
                         "church window", "stained glass art nouveau", "glass mosaic")],
        licence=COMMONS_LICENCE, crop=1.0, recolor=True, rotate=True),
    "bugs": dict(
        sources=[commons("jewel beetle", "beetle macro", "butterfly macro", "butterfly wing",
                         "moth macro", "dragonfly macro", "caterpillar macro", "insect macro",
                         "shield bug", "weevil", "longhorn beetle", "cicada")],
        licence=COMMONS_LICENCE, crop=1.0, recolor=True, rotate=True),
    "minerals": dict(
        sources=[commons("mineral specimen", "crystal cluster", "geode", "agate", "malachite", "opal",
                         "amethyst crystal", "fluorite", "pyrite", "azurite", "tourmaline",
                         "labradorite")],
        licence=COMMONS_LICENCE, crop=1.0, recolor=True, rotate=True),
    "emoji": dict(
        sources=[dict(key="main", kind="zip", size="~8 MB",
                      url="https://github.com/hfg-gmuend/openmoji/releases/latest/download/openmoji-72x72-color.zip")],
        licence="OpenMoji, CC BY-SA 4.0 ('All emojis designed by OpenMoji')",
        crop=1.0, recolor=False, rotate=False, alpha=True),
    "mine": dict(sources=[], licence="your own photos", crop=1.0, recolor=True, rotate=True),
}
# keys 1..9, 0 in the live view
ORDER = ["flowers", "creepy", "puzzle", "textures", "paintings", "glass", "bugs", "minerals",
         "emoji", "mine"]


def raw_dir(name):
    return ROOT / name / "raw"


def bank_path(name, tile, grid):
    return ROOT / name / f"tiles_{tile}_g{grid}.npz"


def list_images(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def ensure_raw(name):
    """Make sure tilesets/<name>/raw has every source of the set, fetching
    whatever is missing. Each finished source leaves a raw/.done_<key>
    marker, so an interrupted download is simply restarted next time."""
    if name not in SETS:
        sys.exit(f"Unknown set '{name}'. Known: {', '.join(SETS)}")
    cfg, raw = SETS[name], raw_dir(name)
    raw.mkdir(parents=True, exist_ok=True)
    if (raw / ".complete").exists():                   # marker from an earlier version
        (raw / ".complete").rename(raw / ".done_main")
    legacy = Path(__file__).resolve().parent / "tiles_raw" / "flower_photos"
    if name == "flowers" and legacy.is_dir() and not (raw / "flower_photos").exists():
        legacy.rename(raw / "flower_photos")           # reuse the v1 download
        (raw / ".done_main").touch()
        print(f"Moved v1 photos {legacy} -> {raw / 'flower_photos'}")
    if not cfg["sources"]:
        if not list_images(raw):
            sys.exit(f"Put your photos in {raw}/ and run build again.")
        return raw
    for src in cfg["sources"]:
        marker = raw / f".done_{src['key']}"
        if marker.exists():
            continue
        print(f"[{name}] fetching {src['key']} ({src['size']}) - licence: {cfg['licence']}")
        if src["kind"] in ("tgz", "zip"):
            fetch(src["url"], src["kind"], raw)
        elif src["kind"] == "commons":
            import sources
            if sources.fetch_commons(src["queries"], raw, src["per_query"]):
                print(f"[{name}] some searches failed; build again later to fill them in")
                continue                       # no marker: retried next time
        elif src["kind"] == "puzzle":
            import sources
            photos = list_images(ensure_raw(src["from_set"]))
            sources.make_puzzle(photos, raw / "pieces", src["n"])
        marker.touch()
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
