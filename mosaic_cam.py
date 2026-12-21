#!/usr/bin/env python3
"""Step 3+4: turn images into flower photomosaics.

    python3 mosaic_cam.py --image test.jpg          # still photo -> test_mosaic.png
    python3 mosaic_cam.py                           # live camera, fullscreen on the TV
    python3 mosaic_cam.py --display stream          # live, MJPEG on http://<pi-ip>:8080/

How one frame becomes a mosaic (all numpy, no per-patch Python loops):
  1. crop the frame to a whole number of TILE x TILE patches
  2. patch means: area-downscale the frame to (cols x rows); with an integer
     factor INTER_AREA is exactly the block mean, i.e. the same as
     frame.reshape(rows, T, cols, T, 3).mean(axis=(1, 3)), only ~10x faster
  3. quantize each mean colour to the 32-level LUT grid -> tile index
  4. tiles[idx] has shape (rows, cols, T, T, 3); transpose to
     (rows, T, cols, T, 3) and reshape back to a full image
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import cv2

from mosaic_common import resize_tiles


def load_tiles_cached(tiles_path, tile):
    """Unpacking + resizing tens of thousands of tiles is slow on a Pi, so the
    resized stack is cached as tiles_<size>.cache.npy (plain .npy loads in
    well under a second). The cache is rebuilt whenever tiles.npz is newer."""
    src = Path(tiles_path)
    cache = src.with_name(f"{src.stem}_{tile}.cache.npy")
    if cache.exists() and cache.stat().st_mtime >= src.stat().st_mtime:
        return np.load(cache)
    print(f"Preparing {tile}px tiles (first run only) ...")
    tiles = np.ascontiguousarray(resize_tiles(np.load(src)["tiles"], tile))
    np.save(cache, tiles)
    return tiles


class Mosaic:
    STAGES = ("means", "lookup", "compose")

    def __init__(self, tiles_path, lut_path, tile=16, topk=1, blend=0.0, correct=0.0, seed=0):
        self.tiles = load_tiles_cached(tiles_path, tile)
        self.correct = float(np.clip(correct, 0, 1))
        # mean BGR of each tile, for --correct
        self.tile_bgr = self.tiles.reshape(len(self.tiles), -1, 3).mean(1).astype(np.float32)
        self.lut = np.load(lut_path)
        if self.lut.max() >= len(self.tiles):
            sys.exit(f"{lut_path} doesn't match {tiles_path}: rerun build_lut.py")
        self.T = tile
        self.topk = max(1, min(topk, self.lut.shape[-1]))
        self.blend = float(np.clip(blend, 0, 1))
        levels = self.lut.shape[0]
        # 0..255 -> LUT cell, as a lookup table (works for any level count)
        self.qtab = (np.arange(256) * levels // 256).astype(np.intp)
        self.rng = np.random.default_rng(seed)
        self._pick = {}
        self.times = dict.fromkeys(self.STAGES, 0.0)

    def pick(self, rows, cols):
        """Which of the top-k candidates each patch uses. Fixed per patch
        position (not re-rolled each frame) so the live image doesn't flicker."""
        if self.topk == 1:
            return 0
        if (rows, cols) not in self._pick:
            self._pick[rows, cols] = self.rng.integers(0, self.topk, (rows, cols))
        return self._pick[rows, cols]

    def render(self, frame):
        T = self.T
        rows, cols = frame.shape[0] // T, frame.shape[1] // T
        frame = frame[:rows * T, :cols * T]
        t0 = time.perf_counter()

        small = cv2.resize(frame, (cols, rows), interpolation=cv2.INTER_AREA)
        t1 = time.perf_counter()

        q = self.qtab[small]                       # (rows, cols, 3) in B, G, R order
        idx = self.lut[q[..., 2], q[..., 1], q[..., 0], self.pick(rows, cols)]
        t2 = time.perf_counter()

        out = self.tiles[idx].transpose(0, 2, 1, 3, 4).reshape(rows * T, cols * T, 3)
        if self.correct > 0:
            # Shift every tile by (patch colour - tile colour) * correct. The
            # shift is split into +/- uint8 parts so OpenCV's fast saturating
            # add/subtract do the work; the flower texture stays intact.
            shift = (small - self.tile_bgr[idx]) * self.correct
            size = (cols * T, rows * T)
            up = lambda a: cv2.resize(np.clip(a, 0, 255).astype(np.uint8), size,
                                      interpolation=cv2.INTER_NEAREST)
            out = cv2.subtract(cv2.add(out, up(shift)), up(-shift))
        if self.blend > 0:
            true = cv2.resize(small, (cols * T, rows * T), interpolation=cv2.INTER_NEAREST)
            out = cv2.addWeighted(out, 1 - self.blend, true, self.blend, 0)
        t3 = time.perf_counter()

        for name, dt in zip(self.STAGES, (t1 - t0, t2 - t1, t3 - t2)):
            self.times[name] += dt
        return out


ROTATIONS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
             270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def orient(img, rotate, hflip):
    """Software flip, then clockwise rotate (same order as the Pi camera path)."""
    if hflip:
        img = cv2.flip(img, 1)
    if rotate in ROTATIONS:
        img = cv2.rotate(img, ROTATIONS[rotate])
    return img


# --------------------------------------------------------------------------
# Sources
# --------------------------------------------------------------------------
class PiCamSource:
    """Pi camera via picamera2. "RGB888" in picamera2 is laid out [B, G, R]
    per pixel, which is exactly OpenCV's BGR, so frames need no conversion.
    hflip and 180 deg happen in the camera pipeline (free; 180 = h+v flip).
    The camera can't do 90/270, so those turn the frame in software after
    capture (~1-2 ms) and the output becomes portrait."""

    def __init__(self, size, rotate, hflip):
        from picamera2 import Picamera2
        from libcamera import Transform
        rot = rotate == 180
        self.sw_rotate = ROTATIONS.get(rotate) if rotate in (90, 270) else None
        self.cam = Picamera2()
        cfg = self.cam.create_video_configuration(
            main={"size": size, "format": "RGB888"},
            transform=Transform(hflip=int(hflip != rot), vflip=int(rot)),
            buffer_count=4,
            controls={"FrameRate": 30},
        )
        self.cam.configure(cfg)
        self.cam.start()

    def read(self):
        frame = self.cam.capture_array("main")
        if self.sw_rotate is not None:
            frame = cv2.rotate(frame, self.sw_rotate)
        return frame

    def close(self):
        self.cam.stop()
        self.cam.close()


class MjpegHttpSource:
    """Reads an MJPEG-over-HTTP stream (e.g. the Android 'IP Webcam' app at
    http://127.0.0.1:8080/video) in plain Python: split the multipart stream
    on JPEG start/end markers and decode each frame with cv2.imdecode.
    Needs no FFmpeg, so it works with OpenCV builds that can't open network
    video (Termux)."""

    def __init__(self, url, size, rotate, hflip):
        import urllib.request
        self.resp = urllib.request.urlopen(url, timeout=10)
        self.buf = b""
        self.size, self.rotate, self.hflip = size, rotate, hflip

    def read(self):
        while True:
            start = self.buf.find(b"\xff\xd8")
            end = self.buf.find(b"\xff\xd9", start + 2) if start >= 0 else -1
            if start >= 0 and end >= 0:
                jpg, self.buf = self.buf[start:end + 2], self.buf[end + 2:]
                frame = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    continue
                # only the newest frame matters: drop any backlog
                if len(self.buf) > 4_000_000:
                    self.buf = b""
                if frame.shape[1::-1] != self.size:
                    frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
                return orient(frame, self.rotate, self.hflip)
            chunk = self.resp.read(65536)
            if not chunk:
                return None
            self.buf += chunk

    def close(self):
        self.resp.close()


class BrowserSource:
    """The phone's camera through Chrome: the stream page (MjpegSink, run
    with --source browser) films with getUserMedia and POSTs JPEG frames to
    /frame. No camera app needed - Chrome keeps the camera while it's open."""

    def __init__(self, sink, size, rotate, hflip):
        self.sink, self.seq = sink, sink.in_seq       # wait for the first new frame
        self.size, self.rotate, self.hflip = size, rotate, hflip
        sink.camera = True
        print("Waiting for the camera: open the page in Chrome and allow camera access ...")

    def read(self):
        while True:
            with self.sink.in_cond:
                self.sink.in_cond.wait_for(lambda: self.sink.in_seq != self.seq, timeout=1.0)
                if self.sink.in_seq == self.seq:
                    continue
                self.seq, jpg = self.sink.in_seq, self.sink.in_jpeg
            frame = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            scale = max(self.size) / max(frame.shape[:2])      # keep the phone's aspect
            if abs(scale - 1) > 0.01:
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            return orient(frame, self.rotate, self.hflip)

    def close(self):
        pass


class CvSource:
    """Any OpenCV source: a webcam index, a video file, or a network stream
    such as tcp://<pi-ip>:8888 from rpicam-vid (the 'laptop does the work'
    fallback)."""

    def __init__(self, spec, size, rotate, hflip):
        self.cap = cv2.VideoCapture(int(spec) if spec.isdigit() else spec)
        if not self.cap.isOpened():
            sys.exit(f"Can't open source {spec}")
        if spec.isdigit():
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        self.size, self.rotate, self.hflip = size, rotate, hflip

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            return None
        if frame.shape[1::-1] != self.size:
            frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        return orient(frame, self.rotate, self.hflip)

    def close(self):
        self.cap.release()


# --------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------
def ensure_desktop_env():
    """Over SSH there's no DISPLAY / WAYLAND_DISPLAY, so a window would have
    nowhere to go. Point it at the Pi's own desktop session: the labwc
    Wayland socket (wayland-0) plus XWayland on :0. Qt/GTK pick whichever
    they support."""
    import os
    if not sys.platform.startswith("linux"):       # Windows/macOS: native windows
        return
    if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
        return
    os.environ.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    os.environ["WAYLAND_DISPLAY"] = "wayland-0"
    os.environ["DISPLAY"] = ":0"
    print("No display in this shell (SSH?): using the Pi desktop "
          "(WAYLAND_DISPLAY=wayland-0, DISPLAY=:0)")


class TvSink:
    """Fullscreen OpenCV window on the Pi's desktop (the HDMI TV)."""
    WIN = "flower mosaic"

    def __init__(self, fullscreen=True):
        ensure_desktop_env()
        # GUI_NORMAL hides the Qt toolbar; the window keeps the aspect ratio
        cv2.namedWindow(self.WIN, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
        cv2.moveWindow(self.WIN, 0, 0)   # first monitor
        if fullscreen:
            cv2.setWindowProperty(self.WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        self.mouse_events = []          # read by mosaic.py: wheel zoom, drag pan
        cv2.setMouseCallback(self.WIN, self._mouse)

    def _mouse(self, event, x, y, flags, _param):
        if event == cv2.EVENT_MOUSEWHEEL:
            self.mouse_events.append(("wheel", x, y, 1 if cv2.getMouseWheelDelta(flags) > 0 else -1))
        elif event == cv2.EVENT_LBUTTONDOWN:
            self.mouse_events.append(("down", x, y, 0))
        elif event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON:
            self.mouse_events.append(("drag", x, y, 0))

    def show(self, img):
        cv2.imshow(self.WIN, img)
        key = cv2.waitKey(1) & 0xFF
        self.last_key = key if key != 255 else None   # for mosaic.py's live controls
        return key not in (ord("q"), 27)      # q / Esc quits (keyboard on the Pi)

    def close(self):
        cv2.destroyAllWindows()


class MjpegSink:
    """MJPEG over HTTP: a browser or VLC on the laptop opens
    http://<pi-ip>:PORT/ (page) or http://<pi-ip>:PORT/stream.mjpg (raw).
    Frames are only JPEG-encoded while somebody is watching."""

    PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,user-scalable=no">
<title>mosaic</title><style>
body{margin:0;background:#0b0d12;color:#d7dce6;font:14px Consolas,monospace;
     display:flex;flex-direction:column;height:100vh;height:100dvh;overflow:hidden}
#v{flex:1;min-height:0;width:100%;object-fit:contain;touch-action:none}
#bar{display:grid;grid-template-columns:repeat(auto-fill,minmax(68px,1fr));gap:5px;padding:6px;
     max-height:45dvh;overflow-y:auto;flex:none;padding-bottom:max(6px,env(safe-area-inset-bottom))}
button{background:#141821;color:#22e4ff;border:1px solid #22e4ff55;border-radius:6px;
       font:inherit;padding:9px 2px;white-space:nowrap}
button.p{color:#ff3cac;border-color:#ff3cac66}
button:active{background:#22e4ff33}
</style></head><body>
<img id="v" src="/stream.mjpg">
<div id="bar">
 <button data-k="1">flowers</button><button data-k="2">creepy</button>
 <button data-k="3">minecraft</button><button data-k="4">glass</button>
 <button data-k="5">deep sea</button><button data-k="6">space</button>
 <button data-k="7">eyes</button><button data-k="8">neon</button>
 <button data-k="9">bugs</button><button data-k="0">paintings</button>
 <button class="p" data-k=",">&lt; deck</button><button class="p" data-k=".">deck &gt;</button>
 <button class="p" data-k="z">zoom +</button><button class="p" data-k="x">zoom -</button>
 <button data-k="-">tiles -</button><button data-k="+">tiles +</button>
 <button data-k="e">edges</button><button data-k="b">blend</button>
 <button class="p" data-k="[">res -</button><button class="p" data-k="]">res +</button>
 <button data-k="s">snap</button>
</div>
<video id="cam" playsinline muted autoplay
  style="position:fixed;top:6px;right:6px;width:72px;border:1px solid #22e4ff;opacity:.7"></video>
<div id="st" style="position:fixed;top:6px;left:8px;color:#22e4ff;font-size:12px"></div>
<script>
const CAMERA=false;
if(CAMERA){(async()=>{
  const cam=document.getElementById('cam'), st=document.getElementById('st'),
        c=document.createElement('canvas'), g=c.getContext('2d');
  try{cam.srcObject=await navigator.mediaDevices.getUserMedia(
        {video:{facingMode:'environment',width:{ideal:960},height:{ideal:720},frameRate:{ideal:30}},audio:false});}
  catch(e){alert('camera: '+e);return;}
  await cam.play();
  let busy=0, sent=0, t0=performance.now(), want=800, kb=0;
  async function push(){            // up to 2 uploads in flight
    const w=cam.videoWidth, h=cam.videoHeight;
    if(!w||busy>=2)return;
    const k=Math.min(1,want/Math.max(w,h)); c.width=Math.round(w*k); c.height=Math.round(h*k);
    g.drawImage(cam,0,0,c.width,c.height); busy++;
    const b=await new Promise(r=>c.toBlob(r,'image/jpeg',0.75));
    try{const r=await fetch('/frame',{method:'POST',body:b});want=+(await r.text())||want;sent++;kb+=b.size/1024;}catch(e){}
    busy--;
    const dt=(performance.now()-t0)/1000;
    if(dt>2){st.textContent=`cam ${c.width}x${c.height}  ${(sent/dt).toFixed(1)} fps  ${(kb/sent||0).toFixed(0)} KB`;sent=0;kb=0;t0=performance.now();}
  }
  const tick=()=>{push();
    if(cam.requestVideoFrameCallback)cam.requestVideoFrameCallback(tick);else setTimeout(tick,33);};
  tick(); setInterval(push,50);
  })();}
const v=document.getElementById('v'), send=q=>fetch('/ev?'+q).catch(()=>{});
document.querySelectorAll('button').forEach(b=>b.onclick=()=>send('k='+encodeURIComponent(b.dataset.k)));
function pos(e){ // screen point -> frame pixel (img uses object-fit: contain)
  const r=v.getBoundingClientRect(), W=v.naturalWidth||1, H=v.naturalHeight||1,
        s=Math.min(r.width/W,r.height/H), ox=(r.width-W*s)/2, oy=(r.height-H*s)/2;
  return [Math.round((e.clientX-r.left-ox)/s), Math.round((e.clientY-r.top-oy)/s)];}
let start=null, moved=false, last=0;
v.onpointerdown=e=>{start=[e.clientX,e.clientY];moved=false;const[x,y]=pos(e);send(`m=down&x=${x}&y=${y}`);};
v.onpointermove=e=>{if(!start)return;
  if(Math.hypot(e.clientX-start[0],e.clientY-start[1])>12)moved=true;
  const t=Date.now(); if(moved&&t-last>40){last=t;const[x,y]=pos(e);send(`m=drag&x=${x}&y=${y}`);}};
v.onpointerup=e=>{if(start&&!moved){const[x,y]=pos(e);send(`m=wheel&x=${x}&y=${y}&d=1`);}start=null;};
</script></body></html>""".encode("utf-8")
    # tap the picture = zoom in there, drag = pan, buttons = the keyboard keys

    def __init__(self, port, quality):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        self.quality = quality
        self.cond = threading.Condition()
        self.jpeg, self.seq, self.clients = None, 0, 0
        self.web_keys, self.mouse_events = [], []     # from the page's buttons / taps
        self.camera = False                           # page films with the phone camera
        self.in_cond, self.in_jpeg, self.in_seq = threading.Condition(), None, 0
        self.want = 800                               # upload long side the mosaic needs
        sink = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path in ("/", "/index.html"):
                    self._send(200, "text/html",
                               sink.PAGE.replace(b"CAMERA=false", b"CAMERA=%s" % (b"true" if sink.camera else b"false")))
                elif self.path.startswith("/snapshot.jpg"):
                    with sink.cond:
                        sink.clients += 1
                        seq = sink.seq
                    try:
                        jpeg = sink.wait_frame(seq)[1]
                    finally:
                        with sink.cond:
                            sink.clients -= 1
                    self._send(200, "image/jpeg", jpeg)
                elif self.path.startswith("/stream.mjpg"):
                    self.stream()
                elif self.path.startswith("/ev?"):
                    from urllib.parse import parse_qs
                    q = {k: v[0] for k, v in parse_qs(self.path[4:]).items()}
                    if q.get("k"):
                        sink.web_keys.append(q["k"][:1])
                    elif q.get("m") in ("down", "drag", "wheel"):
                        sink.mouse_events.append((q["m"], int(q.get("x", 0)),
                                                  int(q.get("y", 0)), int(q.get("d", 0))))
                    self._send(204, "text/plain", b"")
                else:
                    self._send(404, "text/plain", b"not found")

            def do_POST(self):
                if self.path.startswith("/frame"):
                    body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                    with sink.in_cond:
                        sink.in_jpeg, sink.in_seq = body, sink.in_seq + 1
                        sink.in_cond.notify_all()
                    self._send(200, "text/plain", str(sink.want).encode())
                else:
                    self._send(404, "text/plain", b"not found")

            def _send(self, code, ctype, body):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def stream(self):
                self.send_response(200)
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                with sink.cond:
                    sink.clients += 1
                seq = -1
                try:
                    while True:
                        seq, jpeg = sink.wait_frame(seq)
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                         b"Content-Length: %d\r\n\r\n" % len(jpeg))
                        self.wfile.write(jpeg + b"\r\n")
                except ConnectionError:              # viewer went away
                    pass
                finally:
                    with sink.cond:
                        sink.clients -= 1

        ThreadingHTTPServer.daemon_threads = True
        self.server = ThreadingHTTPServer(("", port), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        print(f"MJPEG stream on http://{local_ip()}:{port}/  "
              f"(VLC: http://{local_ip()}:{port}/stream.mjpg)")

    def wait_frame(self, last_seq):
        """Block until there's a frame newer than last_seq."""
        with self.cond:
            self.cond.wait_for(lambda: self.jpeg is not None and self.seq != last_seq)
            return self.seq, self.jpeg

    def show(self, img, force=False):
        if self.clients or force or self.jpeg is None:
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            with self.cond:
                self.jpeg, self.seq = buf.tobytes(), self.seq + 1
                self.cond.notify_all()
        return True

    def close(self):
        self.server.shutdown()


def local_ip():
    """Best guess at this machine's LAN address (no packets are sent)."""
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "localhost"
    finally:
        s.close()


def open_sink(args):
    if args.display == "tv":
        return TvSink(fullscreen=not args.windowed)
    if args.display == "stream":
        return MjpegSink(args.port, args.quality)
    return None


# --------------------------------------------------------------------------
# Runners
# --------------------------------------------------------------------------
def run_live(args, mosaic):
    size = tuple(int(v) for v in args.res.lower().split("x"))
    if args.source == "picam":
        src = PiCamSource(size, args.rotate, args.hflip)
    else:
        src = CvSource(args.source, size, args.rotate, args.hflip)
    sink = open_sink(args)
    print(f"Live: {size[0]}x{size[1]}, {args.tile}px tiles, topk {mosaic.topk}, "
          f"blend {mosaic.blend}, output {args.display}.  Ctrl+C to stop.")

    t_cap = t_out = 0.0
    frames, t_report = 0, time.perf_counter()
    try:
        while True:
            t0 = time.perf_counter()
            frame = src.read()
            if frame is None:
                print("Source ended")
                break
            t1 = time.perf_counter()
            out = mosaic.render(frame)
            t2 = time.perf_counter()
            if sink and not sink.show(out):
                break
            t3 = time.perf_counter()
            t_cap += t1 - t0
            t_out += t3 - t2
            frames += 1

            now = time.perf_counter()
            if now - t_report >= args.stats_every:
                ms = lambda v: f"{1000 * v / frames:5.1f}"
                print(f"{frames / (now - t_report):5.1f} fps | ms/frame: capture {ms(t_cap)}  "
                      + "  ".join(f"{k} {ms(v)}" for k, v in mosaic.times.items())
                      + f"  output {ms(t_out)}", flush=True)
                frames, t_report, t_cap, t_out = 0, now, 0.0, 0.0
                mosaic.times = dict.fromkeys(mosaic.STAGES, 0.0)
    except KeyboardInterrupt:
        pass
    finally:
        src.close()
        if sink:
            sink.close()


def hold(sink, img):
    """Keep showing a still image until q/Esc (TV) or Ctrl+C."""
    print("Showing the mosaic; q/Esc on the Pi or Ctrl+C here to quit.")
    try:
        while sink.show(img):
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    sink.close()


def run_image(args, mosaic):
    img = cv2.imdecode(np.fromfile(args.image, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"Can't read {args.image}")
    img = orient(img, args.rotate, args.hflip)
    t0 = time.perf_counter()
    out = mosaic.render(img)
    dt = time.perf_counter() - t0
    dest = args.out or str(Path(args.image).with_name(Path(args.image).stem + "_mosaic.png"))
    cv2.imwrite(dest, out)
    print(f"{img.shape[1]}x{img.shape[0]} -> {out.shape[1]}x{out.shape[0]} mosaic "
          f"in {dt * 1000:.1f} ms  "
          + "  ".join(f"{k} {v * 1000:.1f}" for k, v in mosaic.times.items())
          + f"  -> {dest}")
    if args.display:
        hold(open_sink(args), out)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", help="process a still image instead of the camera")
    ap.add_argument("--out", help="output file for --image (default <name>_mosaic.png)")
    ap.add_argument("--tiles", default="tiles.npz")
    ap.add_argument("--lut", default="lut.npy")
    ap.add_argument("--tile", type=int, default=16, choices=(8, 16, 32), help="patch size px")
    ap.add_argument("--topk", type=int, default=1, help="tile randomness (1 = off, max 8)")
    ap.add_argument("--blend", type=float, default=0.0,
                    help="0..1, mix in the patch's true colour to hide colour gaps")
    ap.add_argument("--correct", type=float, default=0.0,
                    help="0..1, shift each tile's colour toward its patch (keeps texture)")
    ap.add_argument("--rotate", type=int, default=0, choices=(0, 90, 180, 270),
                    help="clockwise degrees; 90/270 are done in software")
    ap.add_argument("--hflip", action="store_true")
    ap.add_argument("--res", default="1280x960", help="capture resolution WxH")
    ap.add_argument("--source", default="picam",
                    help="'picam', a webcam index, a file, or e.g. tcp://<pi-ip>:8888")
    ap.add_argument("--display", choices=("tv", "stream", "none"),
                    help="output (live default: tv; --image default: only save the file)")
    ap.add_argument("--windowed", action="store_true", help="tv: window instead of fullscreen")
    ap.add_argument("--port", type=int, default=8080, help="stream: HTTP port")
    ap.add_argument("--quality", type=int, default=80, help="stream: JPEG quality")
    ap.add_argument("--stats-every", type=float, default=2.0, help="seconds between fps lines")
    args = ap.parse_args(argv)
    if args.display == "none":
        args.display = None
    elif args.display is None and not args.image:
        args.display = "tv"
    return args


def main():
    args = parse_args()
    mosaic = Mosaic(args.tiles, args.lut, args.tile, args.topk, args.blend, args.correct)
    if args.image:
        run_image(args, mosaic)
    else:
        run_live(args, mosaic)


if __name__ == "__main__":
    main()
