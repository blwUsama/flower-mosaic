# Mosaic Cam

A live photomosaic of a camera feed. Each frame is cut into small patches, and every
patch is swapped for a tiny picture (a flower, a Minecraft block, a jellyfish, a
nebula...) that matches it. From across the room you see the camera image; up close
it's all tiles. Zoom in and every tile is a recognisable picture.

It runs on a **Raspberry Pi 4** (Pi camera, fullscreen on the TV), on a **laptop**
(webcam or the Pi's video), and on an **Android phone** (phone camera through Chrome,
Termux + Ubuntu).

Matching is **edge-aware**: a patch is matched on its shape (a G×G grid of colours), not
only its average colour. A tile that is dark on the left and bright on the right lands on
a vertical edge, so outlines like faces, door frames and text come through.

---

## Quick start

### Raspberry Pi (camera → TV)

```bash
sudo apt install -y python3-picamera2 python3-opencv python3-numpy
git clone https://github.com/blwUsama/flower-mosaic.git ~/flower-mosaic
# copy built decks from the laptop (they're not in git), e.g.
#   scp -r tilesets/<deck>/tiles_*_g2.npz usama@PiThor.local:~/flower-mosaic/tilesets/<deck>/
cd ~/flower-mosaic && python3 mosaic.py run --rotate 90 --tile 32
```

The camera is mounted sideways, so use `--rotate 90` (or `270`). Run it from SSH and it
still shows fullscreen on the TV. Add `--display stream` to watch it in a browser at
`http://<pi-ip>:8080/` instead.

### Laptop

```bash
python -m venv .venv && .venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python mosaic.py run --source 0 --windowed      # webcam 0
```

### Android phone (Termux)

One-time setup: install Termux, then `pkg install proot-distro && proot-distro install ubuntu`,
and inside Ubuntu `apt install -y git python3-opencv python3-numpy` and clone the repo
into `~/flower-mosaic`. (Termux's own OpenCV package is broken; Ubuntu's works.)

Every time:

```bash
proot-distro login ubuntu -- bash -c "cd ~/flower-mosaic && git pull && python3 mosaic.py run --source browser --res 640x480"
```

Then open **`http://127.0.0.1:8080`** in Chrome and allow the camera. Chrome only allows
the camera on `127.0.0.1`/`localhost`, so use exactly that address. The page has buttons
for everything (below); tap the picture to zoom in there and drag to pan.

Decks are copied from the laptop: run `python -m http.server 9000` inside `tilesets/` on
the laptop and download the `tiles_*_g2.npz` files on the phone.

---

## Controls

Keys work in the TV window **and** typed into the SSH terminal (no Enter needed). The
phone page has the same as buttons.

| key | action |
|---|---|
| `1`…`9`, `0` | deck: flowers, creepy, minecraft, glass, deepsea, space, eyes, neon, bugs, paintings |
| `,` `.` | previous / next deck (goes through every built deck, including minerals, food, puzzle, blocks) |
| `+` `-` | tile size: 8 / 16 / 32 px (only sizes that are built) |
| `z` `x` | zoom in / out (also: mouse wheel, or tap on the phone) |
| `i` `j` `k` `l` | pan while zoomed (also: drag) |
| `[` `]` | output resolution, long side 320 … 2560 (`r` cycles) |
| `e` | edge matching on/off |
| `b` | blend in the true colour on/off |
| `s` | snapshot to `snapshots/` |
| `q` / Esc / Ctrl+C | quit |

**Tile size vs resolution.** The output has a fixed number of pixels, so bigger tiles mean
fewer of them: at 640 px wide, 16 px tiles give 40 tiles across (detailed picture, tiny
tiles), 32 px tiles give 20 (blockier picture, tiles you can recognise). A tile's own
detail is fixed when the deck is built: 16 px tiles stay blurry however big you blow
them up. To see tiles clearly, use **32 px tiles** or **zoom in** (zoom always switches to
32 px tiles).

---

## Decks

| key | deck | what | source / licence |
|---|---|---|---|
| 1 | `flowers` | ~11,800 flower photos + stamen close-ups | TensorFlow `flower_photos` (**CC BY 2.0**), [Oxford 102 Flowers](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) (research/personal use), Commons |
| 2 | `creepy` | antique dolls, masks, mannequins, gas masks, plague doctors, spirit photography, memento mori, catacombs, ossuaries, anatomy drawings | Wikimedia Commons |
| 3 | `minecraft` | ~750 blocks + ~780 items, real colours only | **Your own copy of Minecraft Java**, personal use only (see below) |
| 4 | `glass` | stained glass, rose windows, Tiffany glass, glass art, sea glass, paperweights | Wikimedia Commons |
| 5 | `deepsea` | jellyfish, bioluminescence, deep-sea fish, comb jellies, nudibranchs, octopuses, reefs | Wikimedia Commons |
| 6 | `space` | nebulae, galaxies, star clusters, JWST images | Wikimedia Commons (mostly NASA/ESA, public domain / CC BY) |
| 7 | `eyes` | human and animal eyes | Wikimedia Commons |
| 8 | `neon` | neon signs, Tokyo and Times Square at night, light trails | Wikimedia Commons |
| 9 | `bugs` | jewel beetles, butterflies, moths, dragonflies, weevils | Wikimedia Commons |
| 0 | `paintings` | portraits, landscapes, ukiyo-e, manuscripts, frescos | Wikimedia Commons (mostly public domain) |
| `.` | `minerals` | geodes, agate, opal, malachite, crystals | Wikimedia Commons |
| `.` | `food` | sushi, fruit, desserts, macarons, spices (real colours only) | Wikimedia Commons |
| `.` | `puzzle` | 8,000 jigsaw pieces cut from the flower photos | generated |
| `.` | `blocks` | free Minecraft look-alike, used for key 3 until `minecraft` is built | [Luanti / Minetest Game](https://github.com/luanti-org/minetest_game) textures, CC BY-SA 3.0/4.0 |

Also buildable with `--set`: `textures` ([DTD](https://www.robots.ox.ac.uk/~vgg/data/dtd/), research use),
`emoji` ([OpenMoji](https://openmoji.org), CC BY-SA 4.0), and `mine` (your own photos in `tilesets/mine/raw/`).

**Sources.** Besides Wikimedia Commons, decks pull from
[iNaturalist](https://www.inaturalist.org) (most-faved research-grade photos, CC0/CC BY/CC BY-SA:
flowers, bugs, deep sea), [NASA's image library](https://images.nasa.gov) (public domain: space),
[The Met](https://www.metmuseum.org/art/collection) and the
[Cleveland Museum of Art](https://www.clevelandart.org/open-access) (CC0 open access, museum
highlights first: paintings, glass), [Wikidata](https://www.wikidata.org) (the most famous works of
famous painters, ranked by how many Wikipedias cover them, plus Goya's Black Paintings, Caprichos
and Disasters of War for `creepy`), and [Openverse](https://openverse.org) (CC-licensed Flickr photos:
neon, food, eyes, glass). A deck downloads from all its sources at once, so one slow or
rate-limited site never holds it up, and each source records its progress in
`raw/.progress.json` (what the download portal shows).

**All sources** only contain freely licensed files (CC BY, CC BY-SA, public
domain). Each file's licence, author and page is recorded in `tilesets/<deck>/raw/CREDITS.tsv`.
Fine for a personal mosaic; if you publish one, credit the authors listed there.

**Minecraft** textures belong to Mojang and are never downloaded from third parties or put
in this repo. `python3 mosaic.py build --set minecraft --tile 32 16 8` reads them from the
game installed on the machine (open the launcher and play Java Edition once). You can
also point `MINECRAFT_JAR` at a game `.jar`, a resource-pack `.zip`, or a folder of
textures. Animated blocks use their first frame; grass and leaves are tinted plains green;
items are drawn on black.

Raw images and builds stay out of git (`tilesets/` is ignored).

### Building decks

```bash
python3 mosaic.py build --set deepsea space --tile 32 16 8 --grid 2
```

Each deck downloads its own images the first time. Commons often answers "429, slow
down": the downloader waits as long as it's told and says so in the log. Every category
that finishes is marked done, so an interrupted build picks up where it stopped. To grow
a deck later, add a source with a new `key=` in `tilesets.py` (only the new categories
are fetched). It's quicker to build on the laptop and copy only the `tiles_*_g2.npz`
files to the Pi and phone.

---

## Performance

Measured on a laptop, per frame (the Pi 4 is about 5–8× slower, a phone similar or worse):

| tiles | output | tiles on screen | match | compose | JPEG (stream) |
|---|---|---|---|---|---|
| 16 px | 1280×960 | 4,800 | 9 ms | 2 ms | 6 ms |
| 16 px | 2560×1920 | 19,200 | 31 ms | 8 ms | 24 ms |
| 32 px | 1280×960 | 1,200 | 2 ms | 2 ms | 6 ms |
| 32 px | 2560×1920 | 4,800 | 7 ms | 8 ms | 22 ms |

Where the time goes:

1. **Matching** grows with the number of tiles on screen. Bigger tiles are *faster*.
2. **Composing and JPEG-encoding** grow with output pixels, not tile size. At 2560 this
   dominates, and the browser stream pays it twice (build + encode).
3. **Camera input on the phone.** The page sends camera frames to Python as JPEGs. It now
   sends only the resolution the mosaic actually uses (about 160 px, more when zoomed),
   about 25× fewer pixels than before; the page shows the upload size and fps.
4. **Memory.** Decks load the first time you use them and only the last 4 stay in memory
   (`--cache N`). A 32 px deck takes 15–120 MB.

**For the phone:** 640 or 960 output with 32 px tiles, and zoom instead of raising the
resolution. **For the Pi:** 1280 with 16 or 32 px tiles. Storage: all decks at 16 px
≈ 300 MB, at 32 px ≈ 800 MB more. 64 px tiles would be about 4× that and aren't built.

The live loop prints fps and ms per stage (`capture / descriptors / match / compose /
display`) every few seconds; `capture` includes waiting for the camera. If it's too slow,
in this order: lower `--res`, bigger tiles, `--k 16`, `--match-every 2`.

---

## Options

`run` and `image`:

| flag | default | meaning |
|---|---|---|
| `--set NAME` | flowers | starting deck |
| `--tile 8/16/32` | 16 | tile size in px (must be built) |
| `--grid 1/2/3` | 2 | descriptor grid G; 1 = colour only |
| `--edge-weight 0..1` | 0.7 | how much shape counts vs plain colour |
| `--k N` | 32 | shortlist size; lower = faster, less choice |
| `--correct 0..1` | 0 | shift each tile's colour toward its patch, keeping its texture |
| `--blend 0..1` | 0 | mix in the patch's flat colour (`b` toggles; 0.4 if unset) |
| `--rotate 0/90/180/270`, `--hflip` | | camera orientation |

`run` only:

| flag | default | meaning |
|---|---|---|
| `--source` | picam | `picam`, `browser` (phone camera via the page), a webcam index, a video file, `http://…` MJPEG (IP Webcam), `tcp://<pi-ip>:8888` |
| `--res WxH` | 1280x960 | capture resolution |
| `--display tv/stream/none` | tv | fullscreen window, browser page on `--port` (8080), or nothing |
| `--windowed` | | window instead of fullscreen |
| `--quality` | 80 | JPEG quality of the browser stream |
| `--cache N` | 4 | tile banks kept in memory |
| `--match-every N` | 1 | re-match only every Nth frame |
| `--stats-every S` | 3 | seconds between timing lines |

`build`: `--set` and `--tile`/`--grid` (several allowed), `--max-tiles` (default 100000),
`--k`, `--recolor/--no-recolor`, `--augment [mirror|rotate]`, `--bg black|white|both`.

Still image, with a side-by-side of edges off and on:

```bash
python3 mosaic.py image test.jpg --set flowers --compare
```

---

## How it works

1. **Decks** (`tilesets/<name>/`). Source images go in `raw/`. Every image is centre-cropped
   to a square and cached at 32 px (`base_<bg>.npz`, rebuilt when the image count changes).
   Each build writes `tiles_<tile>_g<grid>.npz` with the tiles, mean Lab colours, grid
   descriptors and the lookup table. Transparent images (emoji, Minecraft) are composited
   onto a background; pixel art is scaled with hard edges.
2. **Colour variants** (`--recolor`, on for most photo decks): hue-rotated, darkened and grey
   copies fill colours the photos lack. For flowers they cut the median colour error from
   ΔE 12.9 to 3.5. Off for `minecraft` and `food`, which only look right in real colours.
3. **Grid descriptor.** `grid_lab()` area-shrinks to G×G cells per patch and converts to Lab
   (12 numbers for G=2, 27 for G=3). Tiles and camera frames go through the same function,
   so the descriptors are directly comparable.
4. **Two-stage matching.**
   1. *Shortlist:* a 32³ RGB lookup table gives each patch the K tiles with the closest mean colour.
   2. *Refine:* among those K, minimise `w·shape + (1−w)·colour`. Both terms fold into one
      weighted vector per tile, so it's a single gather and one batched dot product for all patches.
5. **Zoom** crops the frame around the view centre and renders it with the sharpest (32 px)
   tiles, keeping the tile grid aligned while panning.
6. **Augmentation** (`--augment`): mirrored/rotated copies. Same mean colour, different grid,
   so one image covers several edge directions.

On a test image (text, shapes and stripes over a photo), the correlation between the
original's edges and the mosaic's went from 0.48 (colour only) to 0.74 (G=2) and 0.77 (G=3).
Comparison images are in `examples/`.

## Files

| file | what it does |
|---|---|
| `mosaic.py` | entry point: `build` / `image` / `run`, matching, zoom, live controls |
| `tilesets.py` | the decks: sources, licences, per-deck options, key order |
| `sources.py` | Wikimedia Commons downloader (with credits), Minecraft texture reader, jigsaw generator |
| `mosaic_cam.py` | cameras (Pi, webcam, phone browser, IP Webcam), TV window, browser page + stream; also the v1 mosaic |
| `build_tiles.py`, `build_lut.py` | v1 build steps; v2 reuses their cropping, colour variants and coverage stats |
| `mosaic_common.py` | shared helpers: BGR→Lab, nearest-tile search, tile resizing |

**v1** (mean colour only) still works: `build_tiles.py` → `build_lut.py` → `mosaic_cam.py`,
or `mosaic.py` with `--grid 1 --edge-weight 0 --k 1`.

**Laptop fallback** if the Pi is too slow: let the Pi only stream video and run the mosaic
on the laptop.

```bash
# Pi
rpicam-vid -t 0 -n --inline --listen --width 640 --height 480 --framerate 30 -o tcp://0.0.0.0:8888
# laptop
python mosaic.py run --source tcp://<pi-ip>:8888 --windowed
```

## Ideas not done yet

- Patches of different sizes: small tiles where there's detail, big ones on flat areas (a quadtree).
- A gradient feature (Sobel magnitude + orientation) as extra descriptor dimensions.
- Start automatically when the Pi boots.
