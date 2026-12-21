"""Image sources for decks that aren't one downloadable archive.

  * Wikimedia Commons searches: freely licensed photos fetched as small
    thumbnails, with every file's licence and author written to raw/CREDITS.tsv
  * jigsaw pieces: generated locally by cutting another deck's photos into
    randomly rotated puzzle-piece shapes (curvy edges in every direction)
"""
import hashlib
import html
import json
import os
import re
import threading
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


_tls = threading.local()       # per thread: where to report waits (the portal shows them)


def _get(url, tries=8):
    """HTTP GET with backoff on rate limiting / transient errors. On 429
    (too many requests) it waits as long as the server's Retry-After says."""
    host = urllib.parse.urlsplit(url).netloc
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
            msg = f"waiting {wait}s: {host} says {e.code} (rate limit), try {attempt + 1}/{tries}"
            print("  " + msg, flush=True)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == tries - 1:
                raise
            msg = f"waiting {wait}s: network error ({e}), try {attempt + 1}/{tries}"
            print("  " + msg, flush=True)
        report = getattr(_tls, "on_wait", None)
        if report:
            report(msg, time.time() + wait)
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
    prog, cur = progress_for(dest), {}
    _tls.on_wait = lambda m, until: prog.set("commons", cur.get("q", "?"), state="waiting", msg=m, until=until)

    def download(item):
        target = dest / item["file"]
        if target.exists():
            return item
        _tls.on_wait = lambda m, until: prog.set("commons", cur.get("q", "?"), state="waiting", msg=m, until=until)
        try:
            data = _get(item["thumb"])
        except Exception as e:                 # one bad file shouldn't stop the deck
            print(f"  skip {item['title']}: {e}", flush=True)
            prog.fail("commons", cur["q"], str(e))
            return None
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        prog.file("commons", cur["q"], item["file"], item["title"])
        return item

    for qi, q in enumerate(queries, 1):
        slug = re.sub(r"[^a-z0-9]+", "_", q.lower().replace("category:", "")).strip("_")
        have = [f for f in (dest / slug).iterdir() if f.suffix in (".jpg", ".png")] if (dest / slug).is_dir() else []
        label = q.replace("Category:", "")
        cur["q"] = label
        if (dest / slug / ".done").exists() or len(have) >= per_query * 0.95:
            seen.update(f"#{f.name}" for f in have)      # finished on an earlier run: skip it
            total += len(have)
            prog.set("commons", label, state="done", done=len(have), target=max(len(have), 1), folder=slug, force=True)
            print(f"  [{qi}/{len(queries)}] '{q}': {len(have)} images already here (deck so far: {total})",
                  flush=True)
            continue
        prog.set("commons", label, state="listing", done=len(have), target=per_query, folder=slug,
                 msg="asking Commons for the file list", force=True)
        try:
            if q.startswith("Category:"):
                results = list(commons_category(q, per_query))
            else:
                results = list(commons_search(q, per_query))
        except (RuntimeError, urllib.error.URLError) as e:
            print(f"  [{qi}/{len(queries)}] '{q}': failed ({e}), will retry on the next build", flush=True)
            prog.set("commons", label, state="failed", msg=str(e)[:200], force=True)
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
        prog.set("commons", label, state="downloading", target=len(todo), msg=f"{len(results)} files listed",
                 done=sum((dest / it["file"]).exists() for it in todo), force=True)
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
            prog.set("commons", label, state="done", msg="", force=True)
        else:
            prog.set("commons", label, state="partial", msg="some files failed, retried next build", force=True)
        print(f"  [{qi}/{len(queries)}] '{q}': {len(done)} images (deck so far: {total})", flush=True)
    print(f"  {total} images -> {dest}  (licences/authors in CREDITS.tsv)", flush=True)
    return failed


# --------------------------------------------------------------------------
# Progress for the download portal
# --------------------------------------------------------------------------
class Progress:
    """Live status of one deck's downloads in raw/.progress.json: one entry per
    source and category (state, files done / target, failures, wait reason,
    the last few files). Written at most once a second, atomically, so the
    portal can read it any time for almost nothing."""

    def __init__(self, dest):
        self.path = Path(dest) / ".progress.json"
        self.lock = threading.Lock()
        try:
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.data = {}
        for e in self.data.values():                   # a new run: nothing is in flight yet
            if e.get("state") in ("listing", "downloading", "waiting"):
                e["state"], e["msg"] = "queued", ""
        self.written = 0.0

    def _entry(self, source, cat):
        return self.data.setdefault(f"{source}|{cat}", dict(
            source=source, cat=cat, state="queued", done=0, target=0, failed=0, msg="",
            recent=[], started=None, updated=None, folder=""))

    def set(self, source, cat, force=False, **kw):
        with self.lock:
            e = self._entry(source, cat)
            if kw.get("state") not in (None, "waiting"):
                kw.setdefault("until", None)
            e.update(kw)
            now = time.time()
            if kw.get("state") == "downloading" and not e.get("started"):
                e["started"] = now
            e["updated"] = now
            self._flush(force)

    def file(self, source, cat, name, title):
        with self.lock:
            e = self._entry(source, cat)
            e["done"] += 1
            if e["state"] == "waiting":
                e["state"], e["msg"], e["until"] = "downloading", "", None
            e["recent"] = (e["recent"] + [[name, (title or "")[:90], round(time.time())]])[-12:]
            e["updated"] = time.time()
            self._flush()

    def fail(self, source, cat, why):
        with self.lock:
            e = self._entry(source, cat)
            e["failed"] += 1
            e["last_error"] = why[:150]
            self._flush()

    def _flush(self, force=False):
        now = time.time()
        if not force and now - self.written < 1.0:
            return
        self.written = now
        tmp = self.path.with_name(f".progress.{threading.get_ident()}.tmp")
        try:
            tmp.write_text(json.dumps(self.data), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError:                     # the portal was reading it: next write wins
            pass


_progress, _progress_lock = {}, threading.Lock()


def progress_for(dest):
    with _progress_lock:
        key = str(Path(dest).resolve())
        if key not in _progress:
            Path(dest).mkdir(parents=True, exist_ok=True)
            _progress[key] = Progress(dest)
        return _progress[key]


# --------------------------------------------------------------------------
# More free sources (so a deck never waits on one site)
# --------------------------------------------------------------------------
# Each lister yields dicts: id, url (+ optional alt), title, licence, artist, page.
# They're ordered best-first where the source can say what's best: most-faved
# nature photos, museum highlights, the most famous paintings.

def _json(url):
    return json.loads(_get(url))


def inat_lister(taxon, limit):
    """iNaturalist research-grade observations of a taxon, most-faved first,
    CC0 / CC BY / CC BY-SA photos only. iNat asks for ~1 API call a second."""
    base = "https://api.inaturalist.org/v1"
    found = _json(f"{base}/taxa?" + urllib.parse.urlencode(dict(q=taxon, per_page=1)))["results"]
    if not found:
        raise RuntimeError(f"no iNaturalist taxon '{taxon}'")
    tid, got = found[0]["id"], 0
    for page in range(1, 51):
        time.sleep(1.1)
        d = _json(f"{base}/observations?" + urllib.parse.urlencode(dict(
            taxon_id=tid, quality_grade="research", photo_license="cc0,cc-by,cc-by-sa",
            order_by="votes", per_page=200, page=page)))
        if not d.get("results"):
            return
        for r in d["results"]:
            ph = next((p for p in r.get("photos", []) if p.get("license_code") in ("cc0", "cc-by", "cc-by-sa")), None)
            if not ph:
                continue
            t = r.get("taxon") or {}
            yield dict(id=f"inat{ph['id']}", url=re.sub(r"/square\.", "/medium.", ph["url"]),
                       title=t.get("preferred_common_name") or t.get("name", ""),
                       licence=ph["license_code"].upper(), artist=(ph.get("attribution") or "")[:120],
                       page=f"https://www.inaturalist.org/observations/{r['id']}")
            got += 1
            if got >= limit:
                return


_NASA_SKIP = re.compile(r"(?i)\b(astronauts?|press|conference|meeting|ceremony|portrait|briefing|team|"
                        r"employees?|visit|award|launch pad|crew|interview|students?)\b")


def nasa_lister(query, limit):
    """NASA Image Library (public domain): astronomy searches, people/press photos skipped."""
    got = 0
    for page in range(1, 101):
        d = _json("https://images-api.nasa.gov/search?" + urllib.parse.urlencode(
            dict(q=query, media_type="image", page=page)))
        items = d["collection"]["items"]
        if not items:
            return
        for it in items:
            data = it["data"][0]
            href = next((l["href"] for l in it.get("links", []) if l.get("rel") == "preview"), None)
            if not href or _NASA_SKIP.search(data.get("title", "") + " " + data.get("description", "")[:300]):
                continue
            yield dict(id="nasa" + data["nasa_id"], url=href.replace("~thumb.", "~medium."), alt=href,
                       title=data.get("title", ""), licence="NASA, public domain",
                       artist=data.get("center", ""), page=f"https://images.nasa.gov/details/{data['nasa_id']}")
            got += 1
            if got >= limit:
                return
        time.sleep(0.3)


def met_lister(department, limit):
    """The Met's open-access (CC0) objects of one department, museum
    highlights first. Every object needs its own request, so they're read
    6 at a time (The Met allows 80 a second)."""
    base = "https://collectionapi.metmuseum.org/public/collection/v1"
    ids = _json(f"{base}/objects?departmentIds={department}")["objectIDs"] or []

    def one(oid):
        try:
            o = _json(f"{base}/objects/{oid}")
        except Exception:
            return None
        if not (o.get("isPublicDomain") and o.get("primaryImageSmall")):
            return None
        return o

    objs = []
    with ThreadPoolExecutor(6) as pool:
        for o in pool.map(one, ids):
            if o:
                objs.append(o)
    objs.sort(key=lambda o: (not o.get("isHighlight"), not o.get("isTimelineWork")))
    for o in objs[:limit]:
        yield dict(id=f"met{o['objectID']}", url=o["primaryImageSmall"],
                   title=f"{o.get('title', '')} - {o.get('artistDisplayName', '')}".strip(" -"),
                   licence="CC0 (The Met open access)", artist=o.get("artistDisplayName", ""),
                   page=o.get("objectURL", ""))


def cma_lister(query, limit):
    """Cleveland Museum of Art open access (CC0). query is a URL query string,
    e.g. 'type=Painting&highlight=1' or 'q=skull'."""
    got = 0
    params = dict(urllib.parse.parse_qsl(query))
    for skip in range(0, 20000, 100):
        d = _json("https://openaccess-api.clevelandart.org/api/artworks/?" + urllib.parse.urlencode(
            dict(cc0=1, has_image=1, limit=100, skip=skip, **params)))
        if not d.get("data"):
            return
        for a in d["data"]:
            url = ((a.get("images") or {}).get("web") or {}).get("url")
            if not url:
                continue
            who = ((a.get("creators") or [{}])[0] or {}).get("description", "")
            yield dict(id=f"cma{a['id']}", url=url, title=f"{a.get('title', '')} - {who}".strip(" -"),
                       licence="CC0 (Cleveland Museum of Art)", artist=who[:120], page=a.get("url", ""))
            got += 1
            if got >= limit:
                return
        time.sleep(0.3)


def _commons_thumb(file_url, width=250):
    """Commons file URL -> its thumbnail on the image servers (not the API)."""
    name = urllib.parse.unquote(file_url.rsplit("/", 1)[-1]).replace(" ", "_")
    if not name.lower().endswith((".jpg", ".jpeg", ".png")):
        return None, name
    h = hashlib.md5(name.encode()).hexdigest()
    q = urllib.parse.quote(name)
    return f"https://upload.wikimedia.org/wikipedia/commons/thumb/{h[0]}/{h[:2]}/{q}/{width}px-{q}", name


def wikidata_lister(spec, limit):
    """Works by these artists, most famous first (= most Wikipedia languages
    with an article about the work). spec: 'paintings:Artist A;Artist B',
    'any:...' (also prints, drawings) or 'series:Black Paintings;...' (every
    work that is part of these series). Images are Commons thumbnails."""
    kind, artists = spec.split(":", 1)
    artists = [a.strip() for a in artists.split(";") if a.strip()]
    per = max(15, limit // max(1, len(artists)) + 10)
    typ = "?item wdt:P31 wd:Q3305213." if kind == "paintings" else ""
    out = []
    if kind == "series":
        labels = " ".join(f'"{a}"@en' for a in artists)
        q = f'''SELECT ?item ?img ?links ?label ?sl WHERE {{ VALUES ?sl {{ {labels} }}
          ?s rdfs:label ?sl. ?item wdt:P179|wdt:P361 ?s; wdt:P18 ?img; wikibase:sitelinks ?links.
          OPTIONAL {{ ?item rdfs:label ?label. FILTER(lang(?label) = "en") }} }}'''
        rows = _json("https://query.wikidata.org/sparql?" + urllib.parse.urlencode(dict(query=q, format="json")))
        for b in rows["results"]["bindings"]:
            url, fname = _commons_thumb(b["img"]["value"])
            if url:
                out.append(dict(id="wd" + b["item"]["value"].rsplit("/", 1)[-1], url=url,
                                title=f"{b.get('label', {}).get('value', fname)} ({b['sl']['value']})",
                                artist="", licence="public domain (old master)", page=b["item"]["value"],
                                fame=int(b["links"]["value"])))
        artists = []
    for name in artists:
        q = f'''SELECT ?item ?img ?links ?label WHERE {{
          ?c rdfs:label "{name}"@en. ?item wdt:P170 ?c; wdt:P18 ?img; wikibase:sitelinks ?links. {typ}
          OPTIONAL {{ ?item rdfs:label ?label. FILTER(lang(?label) = "en") }}
        }} ORDER BY DESC(?links) LIMIT {per}'''
        try:
            rows = _json("https://query.wikidata.org/sparql?" + urllib.parse.urlencode(dict(query=q, format="json")))
        except Exception as e:
            print(f"  wikidata: {name} failed ({e})", flush=True)
            continue
        for b in rows["results"]["bindings"]:
            url, fname = _commons_thumb(b["img"]["value"])
            if url:
                out.append(dict(id="wd" + b["item"]["value"].rsplit("/", 1)[-1], url=url,
                                title=f"{b.get('label', {}).get('value', fname)} - {name}", artist=name,
                                licence="public domain (old master)", page=b["item"]["value"],
                                fame=int(b["links"]["value"])))
        time.sleep(1.0)
    out.sort(key=lambda d: -d["fame"])
    yield from out[:limit]


def openverse_lister(query, limit):
    """Openverse (CC-licensed Flickr photos). Without an account it gives 240
    results a search and ~100 searches a day, so it's a supplement."""
    got = 0
    for page in range(1, 13):
        d = _json("https://api.openverse.org/v1/images/?" + urllib.parse.urlencode(dict(
            q=query, license="by,by-sa,cc0,pdm", source="flickr", mature="false", page_size=20, page=page)))
        for r in d.get("results", []):
            yield dict(id=f"ov{r['id']}", url=r["url"], title=r.get("title", ""),
                       licence=f"{r.get('license', '').upper()} {r.get('license_version', '')}".strip(),
                       artist=(r.get("creator") or "")[:120], page=r.get("foreign_landing_url", ""))
            got += 1
            if got >= limit:
                return
        if page >= d.get("page_count", 0):
            return
        time.sleep(1.5)


LISTERS = dict(inat=inat_lister, nasa=nasa_lister, met=met_lister, cma=cma_lister,
               wikidata=wikidata_lister, openverse=openverse_lister)


def fetch_listing(kind, cats, dest: Path, per_cat=300, workers=3):
    """Download per category from one of LISTERS, with credits and progress.
    Same rules as fetch_commons: a finished category is marked .done, a
    re-run only fetches what's missing. Returns the categories that failed."""
    lister = LISTERS[kind]
    dest.mkdir(parents=True, exist_ok=True)
    credits = dest / "CREDITS.tsv"
    if not credits.exists():
        credits.write_text("file\ttitle\tlicence\tauthor\tsource\n", encoding="utf-8")
    prog, failed, write = progress_for(dest), [], threading.Lock()
    for cat in cats:
        label = cat if kind != "cma" else cat.replace("q=", "").replace("&", " ")
        if kind == "wikidata":                    # 'paintings:A;B;C' -> 'paintings by A + 2 more'
            what, who = cat.split(":", 1)
            who = who.split(";")
            label = f"{what} by {who[0]}" + (f" + {len(who) - 1} more" if len(who) > 1 else "")
        slug = kind + "_" + re.sub(r"[^a-z0-9]+", "_", label[:40].lower()).strip("_")
        folder = dest / slug
        have = [f for f in folder.iterdir() if f.suffix in (".jpg", ".png")] if folder.is_dir() else []
        if (folder / ".done").exists():
            prog.set(kind, label, state="done", done=len(have), target=max(len(have), 1), folder=slug, force=True)
            continue
        _tls.on_wait = lambda m, until, label=label: prog.set(kind, label, state="waiting", msg=m, until=until)
        prog.set(kind, label, state="listing", done=len(have), target=per_cat, folder=slug, force=True,
                 msg="asking for the file list")
        try:
            items, seen = [], set()
            for it in lister(cat, per_cat):
                if it["id"] not in seen:
                    seen.add(it["id"])
                    items.append(it)
                    if len(items) % 50 == 0:
                        prog.set(kind, label, msg=f"listed {len(items)} so far")
        except Exception as e:
            print(f"  [{kind}] '{label}': listing failed ({e}), retried next build", flush=True)
            prog.set(kind, label, state="failed", msg=str(e)[:200], force=True)
            failed.append(cat)
            continue
        for it in items:
            ext = ".png" if it["url"].split("?")[0].lower().endswith(".png") else ".jpg"
            it["file"] = f"{slug}/{hashlib.md5(it['id'].encode()).hexdigest()[:12]}{ext}"
        prog.set(kind, label, state="downloading", target=len(items), force=True, msg=f"{len(items)} files listed",
                 done=sum((dest / it["file"]).exists() for it in items))

        def download(it):
            target = dest / it["file"]
            if target.exists():
                return True
            _tls.on_wait = lambda m, until: prog.set(kind, label, state="waiting", msg=m, until=until)
            for url in filter(None, (it["url"], it.get("alt"))):
                try:
                    data = _get(url, tries=5)
                    break
                except Exception as e:
                    err = str(e)
            else:
                prog.fail(kind, label, f"{it['title'][:60]}: {err}")
                return False
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            with write:
                with open(credits, "a", encoding="utf-8") as f:
                    f.write("\t".join(x.replace("\t", " ") for x in
                                      [it["file"], it["title"], it["licence"], it["artist"], it["page"]]) + "\n")
            prog.file(kind, label, it["file"], it["title"])
            return True

        with ThreadPoolExecutor(workers) as pool:
            ok = sum(pool.map(download, items))
        if items and ok >= len(items) * 0.95:
            folder.mkdir(parents=True, exist_ok=True)
            (folder / ".done").touch()
            prog.set(kind, label, state="done", msg="", force=True)
        else:
            prog.set(kind, label, state="partial" if items else "failed",
                     msg="no results" if not items else f"{len(items) - ok} files failed, retried next build", force=True)
            failed.append(cat)
        print(f"  [{kind}] '{label}': {ok}/{len(items)} images", flush=True)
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
