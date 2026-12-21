"""Named tile sets: where their source images live and how to fetch them.

Layout (raw images are gitignored):
    tilesets/<name>/raw/                     source images (+ CREDITS.tsv for Commons decks)
    tilesets/<name>/base_<bg>.npz            32 px square crops (cache, rebuilt if raw changes)
    tilesets/<name>/tiles_<tile>_g<grid>.npz built tile bank: tiles, Lab means,
                                             grid descriptors, colour LUT
"""
import io
import re
import os
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(os.environ.get("MOSAIC_TILESETS") or Path(__file__).resolve().parent / "tilesets")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

def commons(*categories, per_query=250, key="commons"):
    """A Commons deck: browse these categories (and 2 levels of subcategories).
    A deck that grows later gets a second source with its own key, so the
    categories it already has aren't fetched again."""
    queries = [f"Category:{c}" for c in categories]
    return dict(key=key, kind="commons", queries=queries, per_query=per_query,
                size=f"up to {len(queries) * per_query} small thumbnails")


COMMONS_LICENCE = "free licences (CC BY / CC BY-SA / public domain), per file in raw/CREDITS.tsv"

SETS = {
    "flowers": dict(
        sources=[dict(key="main", kind="tgz", size="~230 MB",
                      url="https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"),
                 dict(key="oxford102", kind="tgz", size="~345 MB",
                      url="https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz"),
                 commons("Stamens", per_query=600, key="macro")],     # close-ups: clear shapes
        licence="TF flower_photos: CC-BY 2.0 (raw/flower_photos/LICENSE.txt); "
                "Oxford 102: no licence stated, research/personal use",
        crop=1.0, recolor=True, rotate=True),
    "creepy": dict(
        sources=[commons("Halloween costumes", "Antique dolls", "Porcelain dolls", "Mannequins", "Gas masks", "Carnival masks", "Masks", "Death masks", "Plague doctors", "Scarecrows", "Ventriloquist dummies", "Marionettes", "Taxidermy", "Abandoned hospitals"),
                 commons("Spirit photography", "Memento mori", "Catacombs", "Ossuaries", "Skulls in art",
                         "Anatomical illustrations", "Plague doctors", key="darker")],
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
        sources=[commons("Portrait paintings", "Landscape paintings", "Genre paintings", "Baroque paintings", "Impressionist paintings", "Expressionist paintings", "Symbolist paintings", "Ukiyo-e", "Illuminated manuscripts", "Frescos")],
        licence=COMMONS_LICENCE, crop=1.0, recolor=True, rotate=True),
    "glass": dict(
        sources=[commons("Stained glass", "Rose windows", "Tiffany glass", "Glass mosaics", per_query=700),
                 commons("Glass art", "Sea glass", "Glass paperweights", "Dichroic glass", "Glass sculptures",
                         key="art")],
        licence=COMMONS_LICENCE, crop=1.0, recolor=True, rotate=True),
    "bugs": dict(
        sources=[commons("Buprestidae", "Butterflies", "Moths", "Odonata", "Caterpillars", "Pentatomidae", "Curculionidae", "Cerambycidae", "Cicadidae", "Coccinellidae", "Scarabaeidae", "Chrysomelidae")],
        licence=COMMONS_LICENCE, crop=1.0, recolor=True, rotate=True),
    "minerals": dict(
        sources=[commons("Geodes", "Agate", "Malachite", "Opal", "Amethyst", "Fluorite", "Pyrite", "Azurite", "Tourmaline", "Labradorite", "Quartz", "Crystals", "Minerals")],
        licence=COMMONS_LICENCE, crop=1.0, recolor=True, rotate=True),
    "deepsea": dict(
        sources=[commons("Jellyfish", "Bioluminescence", "Deep-sea fish", "Ctenophora", "Nudibranchia",
                         "Octopodidae", "Siphonophorae", "Coral reefs")],
        licence=COMMONS_LICENCE, crop=1.0, recolor=True, rotate=True),
    "space": dict(
        sources=[commons("Nebulae", "Planetary nebulae", "Galaxies", "Images by the James Webb Space Telescope",
                         "Star clusters")],
        licence=COMMONS_LICENCE, crop=1.0, recolor=True, rotate=True),
    "eyes": dict(
        sources=[commons("Human eyes", "Eyes of animals", per_query=1200)],
        licence=COMMONS_LICENCE, crop=1.0, recolor=True, rotate=True),
    "neon": dict(
        sources=[commons("Neon signs", "Night in Tokyo", "Times Square at night", "Light trails",
                         "Cities at night", "Night photography")],
        licence=COMMONS_LICENCE, crop=1.0, recolor=True, rotate=True),
    "food": dict(       # real colours only: no blue sushi
        sources=[commons("Sushi", "Fruits", "Desserts", "Candy", "Macarons", "Spices", "Vegetables", "Cakes")],
        licence=COMMONS_LICENCE, crop=1.0, recolor=False, rotate=True),
    "emoji": dict(
        sources=[dict(key="main", kind="zip", size="~8 MB",
                      url="https://github.com/hfg-gmuend/openmoji/releases/latest/download/openmoji-72x72-color.zip")],
        licence="OpenMoji, CC BY-SA 4.0 ('All emojis designed by OpenMoji')",
        crop=1.0, recolor=False, rotate=False, alpha=True),
    "blocks": dict(
        sources=[dict(key="main", kind="zip", size="~10 MB",
                      url="https://github.com/luanti-org/minetest_game/archive/refs/heads/master.zip",
                      include=r"/mods/[^/]+/(textures/[^/]+\.png|license\.txt)$")],
        licence="Minetest Game (Luanti) textures, CC BY-SA 3.0 / 4.0 - authors in the game's mods/*/license.txt",
        crop=1.0, recolor=True, rotate=True, alpha=True, pixel=True,
        min_opaque=0.97),      # solid blocks only: items, tools and plants are see-through
    # Your own copy of Minecraft Java: textures are read from the game jar on
    # this machine (play the version once in the launcher). Never redistributed:
    # tilesets/ is git-ignored. Override the jar with MINECRAFT_JAR=path.
    "minecraft": dict(
        sources=[dict(key="main", kind="jar", size="local game files")],
        licence="Mojang - from your own installed copy, personal use only, do not share",
        crop=1.0, recolor=False, rotate=False,   # real look: no blue chests, no sideways grass
        alpha=True, pixel=True, min_opaque=0.97),
    "mine": dict(sources=[], licence="your own photos", crop=1.0, recolor=True, rotate=True),
}
# keys 1..9, 0 in the live view
# Live order: keys 1..9, 0 pick the first ten, , and . step through all of them.
# minecraft falls back to 'blocks' (free Luanti look-alike) if it isn't built.
ORDER = ["flowers", "creepy", "minecraft", "glass", "deepsea", "space", "eyes", "neon", "bugs",
         "paintings", "minerals", "food", "puzzle", "blocks"]
# also buildable with --set: textures, emoji, mine (your own photos)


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
            fetch(src["url"], src["kind"], raw, include=src.get("include"))
        elif src["kind"] == "jar":
            import sources
            sources.extract_minecraft(raw)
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


def fetch(url, fmt, dest, max_files=None, include=None):
    wanted = (lambda n: _wanted(n) and re.search(include, n)) if include else _wanted
    dest.mkdir(parents=True, exist_ok=True)
    count = 0
    with urllib.request.urlopen(url) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        stream = io.BufferedReader(_Progress(resp, total), 1 << 20)
        if fmt == "tgz":
            with tarfile.open(fileobj=stream, mode="r|gz") as tar:
                for m in tar:
                    if not m.isfile() or not wanted(m.name):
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
                    if info.is_dir() or not wanted(info.filename):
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
