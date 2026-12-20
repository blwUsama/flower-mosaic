# Flower Mosaic Cam

A live photomosaic of the Raspberry Pi camera, built from tiny flower photos.
Each frame is cut into 16×16 patches, and each patch is swapped for the flower
whose average colour is closest. From across the room you see the camera image,
and up close it's all flowers.

## Files

| file | what it does |
|---|---|
| `build_tiles.py` | **Step 1, run once.** Photos in `tiles_raw/` → square 32 px tiles + Lab mean colour → `tiles.npz`. Prints a colour-coverage report. |
| `build_lut.py` | **Step 2, run once.** For every cell of a 32×32×32 RGB grid, finds the nearest tiles (Lab distance) → `lut.npy`. |
| `mosaic_cam.py` | **Step 3 + 4.** Still image (`--image`) or live camera → mosaic → TV or MJPEG stream. |
| `mosaic_common.py` | Shared helpers: BGR→Lab, chunked nearest-neighbour search, tile resizing. |

## Setup on the Pi

```bash
sudo apt install -y python3-picamera2 python3-opencv python3-numpy
cd ~/flower-mosaic
python3 build_tiles.py --download   # ~220 MB download, then builds tiles.npz
python3 build_lut.py                # a few seconds
```

## Run

```bash
# 1. Still photo first: writes test_mosaic.png
rpicam-still -n -o test.jpg --width 640 --height 480
python3 mosaic_cam.py --image test.jpg
python3 mosaic_cam.py --image test.jpg --display tv     # show it on the TV

# 2. Live, fullscreen on the TV (works from SSH; q/Esc on the Pi keyboard or Ctrl+C to stop)
python3 mosaic_cam.py

# 3. Live, watch from the laptop: browser http://<pi-ip>:8080/  or VLC http://<pi-ip>:8080/stream.mjpg
python3 mosaic_cam.py --display stream
```

| flag | default | meaning |
|---|---|---|
| `--tile 8/16/32` | 16 | patch size in px (smaller = more detail, more flowers, slower) |
| `--res WxH` | 1280x960 | capture resolution (more pixels = more flowers = more detail) |
| `--topk N` | 1 | choose randomly among the N near-equal best tiles (max 8) so flat areas don't repeat one flower |
| `--correct 0..1` | 0 | shift each tile's colour toward its patch; keeps the flower texture (costs a few ms/frame) |
| `--blend 0..1` | 0 | mix in the patch's flat true colour (cruder than `--correct`) |
| `--display tv/stream/none` | tv | output |
| `--rotate 0/90/180/270`, `--hflip` | | camera orientation, clockwise. 180 and hflip are done in the camera hardware; 90/270 in software (portrait output) |
| `--source` | picam | or a webcam index, a video file, or `tcp://<pi-ip>:8888` |
| `--windowed` | | TV: a normal window instead of fullscreen |

Every 2 s the live loop prints the fps and where the time goes:
`capture` (waiting for the camera), `means`, `lookup`, `compose`, `output` (window/JPEG).
`capture` includes idle waiting for the next camera frame, so if it's large while
everything else is small, the camera frame rate is the limit, not the Pi.

### Laptop fallback
If the Pi is too slow, let it only stream H.264 and run the mosaic on the laptop:

```bash
# Pi
rpicam-vid -t 0 -n --inline --listen --width 640 --height 480 --framerate 30 -o tcp://0.0.0.0:8888
# laptop (pip install numpy opencv-python), copy tiles.npz + lut.npy over first
python mosaic_cam.py --source tcp://<pi-ip>:8888 --windowed
```

## How it works

1. **Tiles.** Each photo is center-cropped to a square and area-resized to 32 px.
   Its mean colour is computed in **CIE Lab**, where straight-line distance
   (ΔE) matches perceived colour difference much better than RGB does.
   `mosaic_cam.py` shrinks the tiles to `--tile` on load, so one build serves 8/16/32.
2. **Coverage report.** `build_tiles.py` samples 4096 colours over the whole RGB cube
   and measures the ΔE to the nearest tile, grouped into regions (12 hues + 4 neutrals).
   ΔE above about 15 is a visible mismatch. Flowers are usually weak in blues, cyans and greys.
   Add photos of those colours to `tiles_raw/` (e.g. sky, sea, stones) or use `--blend`.
3. **LUT.** Instead of searching thousands of tiles per patch at runtime, the
   search is done once for all 32,768 quantized colours. Each cell also keeps up to 7 runner-ups,
   but only ones within 6 ΔE of the best, so `--topk` adds variety without wrong colours.
4. **Live loop.** All numpy, no per-patch Python loop:
   - patch means: `cv2.resize(frame, (cols, rows), INTER_AREA)` is exactly the block
     mean (same as `reshape(rows,T,cols,T,3).mean((1,3))`), only much faster
   - `lut[r>>3, g>>3, b>>3]` gives a tile index per patch
   - `tiles[idx]` → `(rows, cols, T, T, 3)` → transpose → reshape → full image
   - `--topk` choices are fixed per patch position, so the image doesn't flicker

Colour order is BGR everywhere (OpenCV's order, which is also what picamera2's
`RGB888` delivers), so frames never need converting.

## Photo sets and licences

Photos stay out of git (`tiles_raw/` is ignored).

- **TensorFlow `flower_photos`** (used by `--download`): ~3,670 Flickr photos of
  daisies, dandelions, roses, sunflowers and tulips, licensed **CC-BY 2.0**. The photographers are credited in
  `tiles_raw/flower_photos/LICENSE.txt`. Fine for a personal project. If you ever
  publish mosaics, credit the photographers.
- **Oxford 102 Flowers** (~8k photos): gathered from the web, with no licence stated by the
  authors. Treat it as research or personal use only and don't redistribute. To use it, extract
  it anywhere under `tiles_raw/` and rerun both build scripts.
- **Your own photos**: drop them in `tiles_raw/` (any subfolder) and rebuild.
