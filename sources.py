"""Image sources for decks that aren't one downloadable archive.

  * Wikimedia Commons searches: freely licensed photos fetched as small
    thumbnails, with every file's licence and author written to raw/CREDITS.tsv
  * jigsaw pieces: generated locally by cutting another deck's photos into
    randomly rotated puzzle-piece shapes (curvy edges in every direction)
"""
import hashlib
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import cv2

USER_AGENT = "MosaicCam/2.0 (personal hobby photomosaic; python-urllib)"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
THUMB_WIDTH = 250            # a standard Commons thumbnail size (served from cache)


def _get(url, tries=8):
    """HTTP GET with backoff on rate limiting / transient errors. On 429
    (too many requests) it waits as long as the server's Retry-After says."""
    for attempt in range(tries):
        wait = min(60, 2 * 2 ** attempt)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                raise
            retry_after = e.headers.get("Retry-After", "")
            if retry_after.isdigit():
                wait = max(wait, min(300, int(retry_after)))
            print(f"  waiting {wait}s: Commons says {e.code} (rate limit), try {attempt + 1}/{tries}",
                  flush=True)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == tries - 1:
                raise
            print(f"  waiting {wait}s: network error ({e}), try {attempt + 1}/{tries}", flush=True)
        time.sleep(wait)


def _api(params):
    """One Commons API call. Calls are strictly one at a time (Wikimedia's
    rule for API clients) with a short pause between them."""
    time.sleep(0.25)
    return json.loads(_get(COMMONS_API + "?" + urllib.parse.urlencode(params)))


def _file_item(page):
    info = (page.get("imageinfo") or [{}])[0]
    if info.get("mime") not in ("image/jpeg", "image/png") or "thumburl" not in info:
        return None
    meta = info.get("extmetadata", {})
    return dict(title=page["title"], thumb=info["thumburl"], page=info.get("descriptionurl", ""),
                licence=_plain(meta.get("LicenseShortName", {}).get("value")),
                artist=_plain(meta.get("Artist", {}).get("value"))[:120])


def commons_category(category, limit, max_depth=2):
    """Yield file dicts from a Commons category and its subcategories
    (breadth-first, up to max_depth levels down). Category listings come from
    the database, not the search engine, so they work when search is busy."""
    queue, seen_cats, got = [(category, 0)], {category}, 0
    while queue and got < limit:
        cat, depth = queue.pop(0)
        cont = {}
        while got < limit:
            data = _api(dict(action="query", format="json", generator="categorymembers",
                             gcmtitle=cat, gcmtype="file", gcmlimit=50, prop="imageinfo",
                             iiprop="url|mime|extmetadata", iiurlwidth=THUMB_WIDTH,
                             iiextmetadatafilter="LicenseShortName|Artist", **cont))
            for p in data.get("query", {}).get("pages", {}).values():
                item = _file_item(p)
                if item:
                    yield item
                    got += 1
                    if got >= limit:
                        return
            cont = {k: v for k, v in data.get("continue", {}).items() if k == "gcmcontinue"}
            if not cont:
                break
        if depth < max_depth:
            data = _api(dict(action="query", format="json", list="categorymembers",
                             cmtitle=cat, cmtype="subcat", cmlimit=50))
            for c in data.get("query", {}).get("categorymembers", []):
                if c["title"] not in seen_cats:
                    seen_cats.add(c["title"])
                    queue.append((c["title"], depth + 1))


def _plain(text):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", html.unescape(text or ""))).strip()


def commons_search(query, limit):
    """Yield dicts (title, thumb, page, licence, artist) for bitmap files."""
    got, offset = 0, 0
    while got < limit:
        params = dict(action="query", format="json", generator="search",
                      gsrsearch=f"{query} filetype:bitmap", gsrnamespace=6, gsrlimit=50,
                      gsroffset=offset, prop="imageinfo", iiprop="url|mime|extmetadata",
                      iiurlwidth=THUMB_WIDTH, iiextmetadatafilter="LicenseShortName|Artist")
        url = COMMONS_API + "?" + urllib.parse.urlencode(params)
        for attempt in range(12):
            data = json.loads(_get(url))
            if "error" not in data:
                break
            # e.g. 'cirrussearch-too-busy-error': search is overloaded, back off
            time.sleep(min(30, 3 * (attempt + 1)))
        else:
            raise RuntimeError(data["error"].get("info", "search failed"))
        time.sleep(0.5)                     # be gentle with the search API
        pages = sorted(data.get("query", {}).get("pages", {}).values(),
                       key=lambda p: p.get("index", 0))
        for p in pages:
            info = (p.get("imageinfo") or [{}])[0]
            if info.get("mime") not in ("image/jpeg", "image/png") or "thumburl" not in info:
                continue
            meta = info.get("extmetadata", {})
            yield dict(title=p["title"], thumb=info["thumburl"], page=info.get("descriptionurl", ""),
                       licence=_plain(meta.get("LicenseShortName", {}).get("value")),
                       artist=_plain(meta.get("Artist", {}).get("value"))[:120])
            got += 1
            if got >= limit:
                return
        offset = data.get("continue", {}).get("gsroffset")
        if not offset:
            return


def fetch_commons(queries, dest: Path, per_query=200, workers=2):
    """For each query ('Category:Name' = browse that category tree, anything
    else = full-text search): list its files, download their thumbnails right
    away and append their credits, so progress is saved category by category.
    Returns the queries that failed; re-running only fetches what's missing."""
    dest.mkdir(parents=True, exist_ok=True)
    credits = dest / "CREDITS.tsv"
    if not credits.exists():
        credits.write_text("file\ttitle\tlicence\tauthor\tsource\n", encoding="utf-8")
    credited = {line.split("\t", 1)[0] for line in credits.read_text(encoding="utf-8").splitlines()[1:]}
    seen, failed, total = set(), [], 0

    def download(item):
        target = dest / item["file"]
        if target.exists():
            return item
        try:
            data = _get(item["thumb"])
        except Exception as e:                 # one bad file shouldn't stop the deck
            print(f"  skip {item['title']}: {e}", flush=True)
            return None
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return item

    for qi, q in enumerate(queries, 1):
        slug = re.sub(r"[^a-z0-9]+", "_", q.lower().replace("category:", "")).strip("_")
        have = [f for f in (dest / slug).iterdir() if f.suffix in (".jpg", ".png")] if (dest / slug).is_dir() else []
        if (dest / slug / ".done").exists() or len(have) >= per_query * 0.95:
            seen.update(f"#{f.name}" for f in have)      # finished on an earlier run: skip it
            total += len(have)
            print(f"  [{qi}/{len(queries)}] '{q}': {len(have)} images already here (deck so far: {total})",
                  flush=True)
            continue
        try:
            if q.startswith("Category:"):
                results = list(commons_category(q, per_query))
            else:
                results = list(commons_search(q, per_query))
        except (RuntimeError, urllib.error.URLError) as e:
            print(f"  [{qi}/{len(queries)}] '{q}': failed ({e}), will retry on the next build", flush=True)
            failed.append(q)
            continue
        todo = []
        for item in results:
            if item["title"] in seen:
                continue
            seen.add(item["title"])
            ext = ".png" if item["thumb"].split("?")[0].lower().endswith(".png") else ".jpg"
            # named by the Commons title, so re-runs find the same file again
            item["file"] = f"{slug}/{hashlib.md5(item['title'].encode()).hexdigest()[:12]}{ext}"
            todo.append(item)
        with ThreadPoolExecutor(workers) as pool:
            done = [it for it in pool.map(download, todo) if it]
        with open(credits, "a", encoding="utf-8") as f:
            for it in done:
                if it["file"] not in credited:
                    credited.add(it["file"])
                    f.write("\t".join([it["file"], it["title"], it["licence"],
                                       it["artist"], it["page"]]) + "\n")
        total += len(done)
        if len(done) >= len(todo) * 0.95:
            (dest / slug).mkdir(parents=True, exist_ok=True)
            (dest / slug / ".done").touch()              # re-runs skip this category
        print(f"  [{qi}/{len(queries)}] '{q}': {len(done)} images (deck so far: {total})", flush=True)
    print(f"  {total} images -> {dest}  (licences/authors in CREDITS.tsv)", flush=True)
    return failed


# --------------------------------------------------------------------------
# Jigsaw pieces
# --------------------------------------------------------------------------
def piece_mask(size, rng):
    """A jigsaw piece: square body, each side a knob out, a hole in, or flat."""
    lo, hi = int(size * 0.2), int(size * 0.8)
    c, r = (lo + hi) // 2, int(size * 0.11)
    off = int(r * 0.55)
    m = np.zeros((size, size), np.uint8)
    cv2.rectangle(m, (lo, lo), (hi, hi), 255, -1)
    for (x, y), (dx, dy) in (((c, lo), (0, -1)), ((hi, c), (1, 0)),
                             ((c, hi), (0, 1)), ((lo, c), (-1, 0))):
        kind = rng.choice(3, p=[0.45, 0.45, 0.10])
        if kind == 0:     # knob
            cv2.circle(m, (x + dx * off, y + dy * off), r, 255, -1, cv2.LINE_AA)
        elif kind == 1:   # hole
            cv2.circle(m, (x - dx * off, y - dy * off), r, 0, -1, cv2.LINE_AA)
    return m


def make_puzzle(photo_paths, dest: Path, n=2500, size=96, seed=0):
    """Cut random crops of the given photos into randomly rotated jigsaw
    pieces lying on a dark table, with a drop shadow and a cut line."""
    dest.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    centre = (size / 2, size / 2)
    for i in range(n):
        img = cv2.imread(str(photo_paths[rng.integers(len(photo_paths))]))
        if img is None:
            continue
        h, w = img.shape[:2]
        s = int(min(h, w) * rng.uniform(0.35, 1.0))
        y, x = rng.integers(0, h - s + 1), rng.integers(0, w - s + 1)
        photo = cv2.resize(img[y:y + s, x:x + s], (size, size), interpolation=cv2.INTER_AREA)

        rot = cv2.getRotationMatrix2D(centre, float(rng.uniform(0, 360)), 1.0)
        mask = cv2.warpAffine(piece_mask(size, rng), rot, (size, size))
        photo = cv2.warpAffine(photo, rot, (size, size), borderMode=cv2.BORDER_REFLECT)

        # Around the piece: its neighbours in the same assembled picture,
        # slightly shaded. (A dark empty table made every tile average out
        # dark, so bright colours had no match: median dE 37.)
        photo = photo.astype(np.float32)
        table = photo * rng.uniform(0.6, 0.8)
        shadow = cv2.GaussianBlur(np.roll(mask, (3, 3), (0, 1)), (0, 0), 2.5)[..., None] / 255
        table *= 1 - 0.3 * shadow
        a = mask[..., None].astype(np.float32) / 255
        out = photo * a + table * (1 - a)
        edge = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        out[edge > 0] *= 0.45                                  # the cut line
        cv2.imwrite(str(dest / f"piece_{i:05d}.jpg"), out.astype(np.uint8),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"  {n} jigsaw pieces -> {dest}")


# --------------------------------------------------------------------------
# Minecraft: block textures from the user's own installed game jar
# --------------------------------------------------------------------------
# Biome-tinted textures are stored grey in the jar; give them plains colours.
_MC_TINT = {"grass": (89, 189, 145), "foliage": (47, 171, 119), "water": (228, 118, 63)}   # BGR


def _mc_tint(name):
    if name.startswith(("grass_block_top", "grass_block_side_overlay", "short_grass", "tall_grass", "fern",
                        "large_fern", "vine", "sugar_cane")):
        return _MC_TINT["grass"]
    if "leaves" in name and not name.startswith(("cherry", "azalea", "flowering", "pale")):
        return _MC_TINT["foliage"]
    if name.startswith("water"):
        return _MC_TINT["water"]
    return None


def find_minecraft_jar():
    import glob, os
    if os.environ.get("MINECRAFT_JAR"):            # a jar, resource-pack zip or folder
        return Path(os.environ["MINECRAFT_JAR"])
    roots = [Path(os.environ.get("APPDATA", "")) / ".minecraft", Path.home() / ".minecraft",
             Path.home() / "Library/Application Support/minecraft"]
    roots += [Path(p) for p in glob.glob(os.path.join(os.environ.get("LOCALAPPDATA", ""), "Packages",
                                                      "Microsoft.4297127D64EC6*", "LocalCache", "Roaming", ".minecraft"))]
    jars = [j for r in roots for j in r.glob("versions/*/*.jar")
            if re.fullmatch(r"\d+\.\d+(\.\d+)?", j.stem)]          # releases only, no snapshots/mods
    if not jars:
        raise SystemExit("No Minecraft Java game files found. Open the Minecraft Launcher, "
                         "press PLAY on Java Edition once, then build again.")
    key = lambda j: tuple(int(x) for x in j.stem.split("."))
    return max(jars, key=key)


def extract_minecraft(dest):
    import zipfile
    import cv2
    import numpy as np
    jar = find_minecraft_jar()
    out = Path(dest) / "block"
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    if jar.is_dir():               # an unpacked jar / resource pack / plain folder of block PNGs
        files = [(str(p.relative_to(jar)).replace("\\", "/"), p.read_bytes) for p in jar.rglob("*.png")]
        if any("/textures/block/" in "/" + f for f, _ in files):
            files = [(f, r) for f, r in files if re.search(r"/textures/(block|item)/", "/" + f)]
    else:                          # the game jar or a resource-pack .zip
        z = zipfile.ZipFile(jar)
        files = [(f, (lambda f=f: z.read(f))) for f in z.namelist()
                 if f.endswith(".png") and re.search(r"/textures/(block|item)/", "/" + f)]
    for name, read in files:
        stem = Path(name).stem.lower()
        item = "/textures/item/" in "/" + name
        img = cv2.imdecode(np.frombuffer(read(), np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]
        if h > w:                                   # animated strip: first frame
            img = img[:w]
        tint = _mc_tint(stem)
        if tint is not None:
            c = img[..., :3].astype(np.float32) * (np.array(tint, np.float32) / 255)
            img[..., :3] = c.astype(np.uint8)
        if item:            # swords, food, spawn eggs...: drawn on black, as opaque tiles
            if img.shape[2] < 4 or (img[..., 3] > 0).mean() < 0.15:
                continue
            a = img[..., 3:4].astype(np.float32) / 255
            img = (img[..., :3].astype(np.float32) * a).astype(np.uint8)
            stem = "item_" + stem
        cv2.imwrite(str(out / f"{stem}.png"), img)
        n += 1
    print(f"  {n} block textures from {jar}")
