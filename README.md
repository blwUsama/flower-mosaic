# Mosaic Cam

A live photomosaic of the Raspberry Pi camera. Each frame is cut into small patches,
and each patch is replaced by a tiny picture (a flower, an emoji, a texture...) that
matches it. From across the room you see the camera image; up close it's all tiles.

**v2 is edge-aware:** a patch is matched on its *shape* (a G×G grid of colours), not only
its average colour. A tile that is dark on the left and bright on the right lands on a
vertical edge, so outlines like faces, door frames and text come through.

## Files

| file | what it does |
|---|---|
| `mosaic.py` | **v2 entry point**: `build` / `image` / `run` |
| `tilesets.py` | named tile sets: folders, downloads, licences |
| `mosaic_cam.py` | v1 live/still mosaic; also provides the camera, TV window and MJPEG stream used by v2 |
| `build_tiles.py`, `build_lut.py` | v1 build steps; v2 reuses their cropping, colour variants and coverage stats |
| `mosaic_common.py` | shared helpers: BGR→Lab, nearest-tile search, tile resizing |

## Setup on the Pi

```bash
sudo apt install -y python3-picamera2 python3-opencv python3-numpy
cd ~/flower-mosaic
python3 mosaic.py build --set flowers emoji --tile 8 16 32 --grid 2
python3 mosaic.py build --set textures --grid 2          # 625 MB download, optional
```

Each set downloads itself the first time (an interrupted download restarts on the next
build). If the v1 photos are in `tiles_raw/flower_photos`, they are moved into the new
place instead of being downloaded again.

## Run

```bash
# 1. Still image first: saves edges off / edges on and a side-by-side comparison
rpicam-still -n -o test.jpg --width 640 --height 480
python3 mosaic.py image test.jpg --set flowers --compare

# 2. Live, fullscreen on the TV
python3 mosaic.py run --rotate 90

# 3. Live, watch from the laptop: http://<pi-ip>:8080/
python3 mosaic.py run --rotate 90 --display stream
```

### Live keys

They work in the TV window **and** typed straight into the SSH terminal (no Enter needed).

| key | action |
|---|---|
| `1` `2` `3` `4` | tile set: flowers / emoji / textures / mine (all built sets are preloaded) |
| `e` | edge matching on/off, to compare with v1 |
| `+` `-` | tile size, stepping through the sizes you've built |
| `b` | blend in the true colour on/off |
| `s` | snapshot to `snapshots/` (mosaic + camera frame) |
| `q` / Esc / Ctrl+C | quit |

### Flags

| flag | default | meaning |
|---|---|---|
| `--set NAME` | flowers | starting tile set |
| `--tile 8/16/32` | 16 | patch size in px (must be built) |
| `--grid 1/2/3` | 2 | descriptor grid G. 1 = colour only |
| `--edge-weight 0..1` | 0.7 | how much shape counts vs plain colour. 0 = colour only |
| `--k N` | 32 | shortlist size. Lower = faster, less choice |
| `--res WxH` | 1280x960 | capture resolution |
| `--rotate 0/90/180/270`, `--hflip` | | camera orientation (90/270 give portrait) |
| `--correct 0..1` | 0 | shift each tile's colour toward its patch, keeping its texture |
| `--blend 0..1` | 0 | mix in the patch's flat colour (`b` toggles; 0.4 if unset) |
| `--match-every N` | 1 | re-match tiles every Nth frame only (speed fallback) |
| `--display tv/stream/none` | tv | fullscreen on the TV, MJPEG on :8080, or nothing |
| `--source` | picam | or a webcam index, a video file, `tcp://<pi-ip>:8888` |

**v1 behaviour:** `--grid 1 --edge-weight 0 --k 1` (build with `--grid 1` first).

Build flags: `--set` (several allowed), `--tile` and `--grid` (several allowed),
`--augment [mirror|rotate]`, `--bg black|white|both` (emoji), `--recolor/--no-recolor`,
`--max-tiles` (default 40000), `--k` (shortlist stored in the LUT, default 32).

### Speed

Every few seconds the live loop prints the fps and ms per frame for
`capture / descriptors / match / compose / display`. `capture` includes waiting for the
camera, so if it dominates, the camera frame rate is the limit.

On a laptop: 640×480 at K=32 takes about 8 ms per frame, and 1280×960 about 25 ms.
Expect the Pi 4 to be 5–8× slower. If it's too slow, tune in this order: `--res 640x480`,
`--k 16`, `--grid 2` (rather than 3), `--match-every 2`.

## How v2 works

1. **Tile sets** (`tilesets/<name>/`). Source images go in `raw/`. Every image is
   center-cropped to a square and cached at 32 px (`base_<bg>.npz`), and each build writes
   `tiles_<tile>_g<grid>.npz` with the tiles, mean Lab colours, grid descriptors and the LUT.
2. **Emoji** have transparent backgrounds, so they're alpha-composited onto `--bg`
   (black by default; `both` keeps a black and a white version so a patch can choose).
   Glyphs that are under 15 % opaque are skipped.
3. **Colour variants** (`--recolor`, on for flowers/textures/mine). Hue-rotated copies,
   darkened copies and grey copies fill the colours the photos lack. For flowers they cut the median
   colour error from ΔE 12.9 to 3.5.
4. **Grid descriptor.** `grid_lab()` area-shrinks an image of patches to G×G cells per patch
   and converts to Lab, giving 12 numbers for G=2 and 27 for G=3. Tiles are laid out as one big
   sheet and go through the *same* function as camera frames, so the descriptors are directly
   comparable (verified to be identical).
5. **Two-stage matching.**
   1. *Shortlist:* the 32³ colour LUT gives each patch the K tiles with the closest mean colour.
   2. *Refine:* among those K, minimise `w·shape + (1−w)·colour` (squared distances).
      Both terms fold into one weighted vector per tile, so this is a single gather and a
      batched dot product for all patches at once.
6. **Augmentation** (`--augment`): mirrored and rotated copies. The mean colour is the same but the
   grid changes, so one image covers several edge directions. Emoji get mirrors only unless you pass
   `--augment rotate`. With the 40k cap it trades away colour variety
   (flowers: edges 0.735 → 0.751, colour ΔE 3.5 → 6.6), so raise `--max-tiles` if you use it.

Test image (text, shapes and stripes over a photo), correlation between the original's edges
and the mosaic's: edges off 0.48, G=2 0.74, G=3 0.77. The comparison images are in `examples/`.

## Tile sets and licences

Raw images and builds stay out of git (`tilesets/` is ignored).

| set | source | licence |
|---|---|---|
| `flowers` | TensorFlow `flower_photos`, ~3,670 Flickr photos | **CC-BY 2.0**. Photographers are listed in `raw/flower_photos/LICENSE.txt`; credit them if you publish mosaics |
| `emoji` | [OpenMoji](https://openmoji.org) 72×72 colour PNGs, ~4,500 | **CC BY-SA 4.0**. Credit "All emojis designed by OpenMoji"; shared derivatives must keep the same licence |
| `textures` | [DTD](https://www.robots.ox.ac.uk/~vgg/data/dtd/), 5,640 texture photos | no formal licence; the authors say it's "made available ... for research purposes". Fine for a personal project, don't redistribute. Cite Cimpoi et al., CVPR 2014 |
| `mine` | your photos in `tilesets/mine/raw/` | yours |

## v1 scripts

`build_tiles.py` → `build_lut.py` → `mosaic_cam.py` still work as before (mean colour only,
`tiles.npz` / `lut.npy`). Note that `mosaic.py build` moves `tiles_raw/flower_photos` into
`tilesets/flowers/raw/`, so to rebuild v1 afterwards use
`python3 build_tiles.py --src tilesets/flowers/raw`.

### Laptop fallback

If the Pi is too slow, let it only stream H.264 and run the mosaic on the laptop
(`pip install -r requirements.txt`, then copy `tilesets/` over):

```bash
# Pi
rpicam-vid -t 0 -n --inline --listen --width 640 --height 480 --framerate 30 -o tcp://0.0.0.0:8888
# laptop
python mosaic.py run --source tcp://<pi-ip>:8888 --windowed
```
