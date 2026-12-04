"""
Oil-pastel painting animation (live OpenCV window, no video file).

Strokes appear on a dark canvas, big blocking strokes first and fine detail
last, with paper grain showing through. Faces are detected and kept sharp.
The image is processed at its ORIGINAL pixel size (never resized or cropped).

Run:
    python oil_pastel.py                    # paints BTS.PNG
    python oil_pastel.py other.jpg          # paints another image
    python oil_pastel.py --detail 1         # fastest, roughest
    python oil_pastel.py --detail 5         # slowest, finest

Controls:  Esc  or  the window's X  -> stop immediately and close.
When painting finishes the window stays open; press Esc / X to close it.

SPEED / DETAIL
    --detail N   (1 .. 5, default DEFAULT_DETAIL below)
        1  fastest   4 brush sizes, sparse strokes   (~ rough sketch, still recognisable)
        2            5 brush sizes
        3  default   6 brush sizes, balanced
        4            all 7 brush sizes
        5  finest    all 7 brush sizes, dense strokes (slowest)
    Each step up adds finer brushes and/or denser strokes, so it does more
    work. Edit PRESETS below for custom trade-offs.

Requires: pip install opencv-python numpy
"""
import argparse
import math
import os
import sys
import time

import cv2
import numpy as np

# ---------------------------------------------------------------- settings
DEFAULT_IMAGE = "BTS.PNG"
DEFAULT_DETAIL = 3          # 1 (fast) .. 5 (fine)
WINDOW_SCALE = 0.85         # initial window size relative to the image
WINDOW_TITLE = "Oil Pastel  -  Esc or X to quit"
SHOW_INTERVAL = 1 / 30      # redraw the window at most this often (seconds)
POLL_INTERVAL = 0.010       # check Esc / X at least this often (seconds)

# (brush width as fraction of the short side, stroke length in widths, colour tolerance)
LAYERS = [
    (0.070, 2.2, 70),
    (0.040, 2.4, 55),
    (0.024, 2.8, 45),
    (0.014, 3.2, 38),
    (0.008, 3.6, 32),
    (0.0045, 4.0, 26),
    (0.0026, 4.5, 22),
]

# layers      : how many brush sizes are used (more = finer detail, slower)
# spacing     : stroke spacing in brush widths (smaller = denser, slower)
# thr         : repaint only where colour error exceeds this (higher = faster)
# cascades    : face detectors to run (more = finds more faces, slower)
PRESETS = {
    1: dict(layers=4, spacing=0.95, thr=16, cascades=1),
    2: dict(layers=5, spacing=0.85, thr=13, cascades=1),
    3: dict(layers=6, spacing=0.75, thr=11, cascades=3),
    4: dict(layers=7, spacing=0.65, thr=9, cascades=3),
    5: dict(layers=7, spacing=0.52, thr=6, cascades=3),
}


class Cancelled(Exception):
    """Raised the moment the user presses Esc or closes the window."""


# ------------------------------------------------------------------ viewer
class NullViewer:
    """Used with --no-window (and for tests): same interface, no GUI."""
    def attach(self, canvas): pass
    def pump(self): pass
    def finish(self): pass


class Viewer:
    """Resizable OpenCV window that also polls Esc / X very often."""

    def __init__(self, shape, gmul3):
        h, w = shape[:2]
        self.gmul3 = gmul3
        self.canvas = None
        self.out = np.zeros((h, w, 3), np.uint8)
        cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(WINDOW_TITLE, max(200, int(w * WINDOW_SCALE)),
                         max(150, int(h * WINDOW_SCALE)))
        cv2.imshow(WINDOW_TITLE, self.out)
        cv2.waitKey(30)  # let the window actually appear before we check its state
        self._last_poll = self._last_show = time.perf_counter()

    def attach(self, canvas):
        self.canvas = canvas

    def _closed(self):
        try:
            return cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:
            return True

    def _show(self):
        if self.canvas is not None:
            cv2.multiply(self.canvas, self.gmul3, dst=self.out, scale=1 / 128.0)
        cv2.imshow(WINDOW_TITLE, self.out)

    def pump(self):
        """Cheap to call constantly: does real work only every POLL_INTERVAL."""
        now = time.perf_counter()
        if now - self._last_poll < POLL_INTERVAL:
            return
        self._last_poll = now
        if now - self._last_show >= SHOW_INTERVAL:
            self._last_show = now
            self._show()
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or self._closed():
            raise Cancelled

    def finish(self):
        """Show the final picture and wait until the user closes the window."""
        self._show()
        while True:
            key = cv2.waitKey(30) & 0xFF
            if key == 27 or self._closed():
                return


# ------------------------------------------------------------------- utils
def find_image(arg):
    name = arg or DEFAULT_IMAGE
    here = os.path.dirname(os.path.abspath(__file__))
    for base in ("", here):
        p = os.path.join(base, name) if base else name
        if os.path.isfile(p):
            return p
        folder = os.path.dirname(p) or "."          # case-insensitive fallback (bts.png)
        if os.path.isdir(folder):
            for f in os.listdir(folder):
                if f.lower() == os.path.basename(p).lower():
                    return os.path.join(folder, f)
    raise SystemExit(f"Image not found: {name}  (looked in the current folder and next to the script)")


def load_image(path):
    data = np.fromfile(path, dtype=np.uint8)        # unicode-safe path handling
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"Could not read image: {path}")
    return img                                      # original size, untouched


def paper_grain(h, w, nrng):
    """Fine + medium noise, like the tooth of pastel paper. Values in 0..1."""
    fine = nrng.rand(h, w).astype(np.float32)
    med = cv2.resize(nrng.rand(h // 3 + 1, w // 3 + 1).astype(np.float32), (w, h),
                     interpolation=cv2.INTER_CUBIC)
    g = 0.65 * fine + 0.35 * med
    return ((g - g.min()) / (g.max() - g.min() + 1e-6)).astype(np.float32)


def detect_faces(img, n_cascades):
    """Face boxes (x, y, w, h) in ORIGINAL pixel coordinates.
    Detection runs on a temporary downscaled grayscale copy purely for speed;
    the image being painted is never resized."""
    h, w = img.shape[:2]
    s = min(1.0, 800 / max(h, w))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if s < 1:
        gray = cv2.resize(gray, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    gray = cv2.equalizeHist(gray)
    names = ["haarcascade_frontalface_alt2.xml", "haarcascade_frontalface_default.xml",
             "haarcascade_profileface.xml"][:n_cascades]
    m = max(20, int(min(h, w) * s) // 22)
    boxes = []
    for name in names:
        try:
            path = cv2.data.haarcascades + name
            if not os.path.exists(path):
                continue
            f = cv2.CascadeClassifier(path).detectMultiScale(gray, 1.08, 4, minSize=(m, m))
            boxes += [tuple(int(v / s) for v in b) for b in f]
        except Exception:
            pass
    merged = []
    for b in sorted(boxes, key=lambda b: -b[2] * b[3]):
        if not any(abs(b[0] + b[2] / 2 - q[0] - q[2] / 2) < q[2] * 0.5 and
                   abs(b[1] + b[3] / 2 - q[1] - q[3] / 2) < q[3] * 0.5 for q in merged):
            merged.append(b)
    return merged


def smooth(a, sigma):
    """Gaussian blur. Large blurs run on a temporary downscaled copy (they are
    smooth anyway) and are scaled back up to the full size -> much faster."""
    f = 1.0 if sigma <= 5 else (0.5 if sigma <= 14 else 0.25)
    if f == 1.0:
        return cv2.GaussianBlur(a, (0, 0), sigma)
    small = cv2.resize(a, (0, 0), fx=f, fy=f, interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma * f)
    return cv2.resize(small, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR)


# ----------------------------------------------------------------- strokes
def trace(ref, ox, oy, x, y, px, py, step, max_steps, lim, cb, cg, cr, h, w):
    """Walk along the edge direction field until the colour changes."""
    pts = []
    ri, oxi, oyi = ref.item, ox.item, oy.item
    for _ in range(max_steps):
        xi, yi = int(x), int(y)
        if xi < 0 or yi < 0 or xi >= w or yi >= h:
            break
        if abs(ri(yi, xi, 0) - cb) + abs(ri(yi, xi, 1) - cg) + abs(ri(yi, xi, 2) - cr) > lim:
            break
        dx, dy = oxi(yi, xi), oyi(yi, xi)
        if dx * px + dy * py < 0:
            dx, dy = -dx, -dy
        dx, dy = 0.6 * dx + 0.4 * px, 0.6 * dy + 0.4 * py
        n = math.hypot(dx, dy) or 1.0
        dx, dy = dx / n, dy / n
        x += dx * step
        y += dy * step
        px, py = dx, dy
        pts.append((x, y))
    return pts


SMALL_BRUSH = 8   # brushes up to this many px wide use the fast direct-draw path


def paint_stroke(canvas, grain, x, y, ref, ox, oy, width, length_w, lim, pf, shade, h, w):
    xi, yi = min(max(int(x), 0), w - 1), min(max(int(y), 0), h - 1)
    cb, cg, cr = ref.item(yi, xi, 0), ref.item(yi, xi, 1), ref.item(yi, xi, 2)   # OpenCV = BGR
    a0x, a0y = ox.item(yi, xi), oy.item(yi, xi)
    step = max(1.2, width * 0.3)
    max_steps = max(2, int(length_w * width / step / 2))
    fwd = trace(ref, ox, oy, x, y, a0x, a0y, step, max_steps, lim, cb, cg, cr, h, w)
    bwd = trace(ref, ox, oy, x, y, -a0x, -a0y, step, max_steps, lim, cb, cg, cr, h, w)
    pts = bwd[::-1] + [(x, y)] + fwd
    n = len(pts)
    if n < 3:
        pts = [(x - a0x * step, y - a0y * step), (x, y), (x + a0x * step, y + a0y * step)]
        n = 3
    # outline of a tapered blob around the centre line (plain Python: tiny lists)
    half = width * 0.5 * pf
    left, right = [], []
    for i in range(n):
        px, py = pts[i]
        qx, qy = pts[min(i + 1, n - 1)]
        rx, ry = pts[max(i - 1, 0)]
        tx, ty = qx - rx, qy - ry
        tl = math.hypot(tx, ty) or 1.0
        nx, ny = -ty / tl, tx / tl
        r = max(0.6, math.sin(math.pi * (i + 0.5) / n) ** 0.55 * half)
        left.append((px + nx * r, py + ny * r))
        right.append((px - nx * r, py - ny * r))
    outline = left + right[::-1]
    poly = np.array(outline, np.float32)
    k = 1.0 + shade

    if width <= SMALL_BRUSH:
        # fast path: native anti-aliased fill straight onto the canvas
        col = (min(255, int(cb * k)), min(255, int(cg * k)), min(255, int(cr * k)))
        cv2.fillPoly(canvas, [np.round(poly * 8).astype(np.int32)], col, cv2.LINE_AA, shift=3)
        return

    # full path: grainy, dry-edged pastel compositing in a small region
    lo = np.floor(poly.min(0)).astype(int) - 2
    hi = np.ceil(poly.max(0)).astype(int) + 3
    x0, y0 = max(0, lo[0]), max(0, lo[1])
    x1, y1 = min(w, hi[0]), min(h, hi[1])
    if x1 <= x0 or y1 <= y0:
        return
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(mask, [np.round((poly - (x0, y0)) * 8).astype(np.int32)], 255,
                 cv2.LINE_AA, shift=3)
    m = mask.astype(np.float32) * (1 / 255)
    kk = max(3, int(width * 0.3) | 1)
    soft = cv2.blur(m, (kk, kk))                    # core stays solid, edges break up
    g = grain[y0:y1, x0:x1]
    alpha = np.clip(m * 3.3 + soft * 3.6 - g * 1.8 - 1.48, 0, 1) * np.minimum(1, m * 2)
    roi = canvas[y0:y1, x0:x1].astype(np.float32)
    col = np.array((cb, cg, cr), np.float32) * (k - 0.06 + g * 0.12)[..., None]
    roi += alpha[..., None] * (np.minimum(col, 255) - roi)
    canvas[y0:y1, x0:x1] = (roi + 0.5).astype(np.uint8)


def make_candidates(h, w, spacing, err_s, face_limit, width, thr, nrng):
    xs = np.arange(spacing // 2, w, spacing, dtype=np.float32)
    ys = np.arange(spacing // 2, h, spacing, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    gx = (gx + nrng.uniform(-0.5, 0.5, gx.shape) * spacing).ravel()
    gy = (gy + nrng.uniform(-0.5, 0.5, gy.shape) * spacing).ravel()
    xi = np.clip(gx, 0, w - 1).astype(np.int32)
    yi = np.clip(gy, 0, h - 1).astype(np.int32)
    e = err_s[yi, xi]
    keep = (e > thr) & (width <= face_limit[yi, xi])
    gx, gy, e = gx[keep], gy[keep], e[keep]
    order = np.argsort(-(e * nrng.uniform(0.5, 1.5, e.shape)))   # worst error first
    n = len(order)
    return (gx[order], gy[order], nrng.uniform(0.85, 1.15, n),
            nrng.uniform(0.85, 1.10, n), nrng.uniform(-0.04, 0.04, n))


# -------------------------------------------------------------------- main
def run(img, viewer, detail, bg, grain, nrng, face_boxes, restore, stats):
    h, w = img.shape[:2]
    short = min(h, w)
    P = PRESETS[detail]
    canvas = (np.zeros((h, w, 3), np.uint8) if bg == "black"
              else np.full((h, w, 3), (232, 238, 240), np.uint8))
    viewer.attach(canvas)

    face_limit = np.full((h, w), 1e9, np.float32)   # biggest brush allowed inside faces
    for (fx, fy, fw, fh) in face_boxes:
        cv2.ellipse(face_limit, (int(fx + fw / 2), int(fy + fh / 2)),
                    (int(fw * 0.62), int(fh * 0.72)), 0, 0, 360, float(fw * 0.20), -1)

    g0 = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.2)
    gy0, gx0 = np.gradient(g0)
    jxx0, jyy0, jxy0 = gx0 * gx0, gy0 * gy0, gx0 * gy0   # computed once, reused per layer
    viewer.pump()

    for li, (wf, len_w, tol) in enumerate(LAYERS[:P["layers"]]):
        width = max(2.0, wf * short)
        lim = tol * 1.7
        ref = smooth(img, max(0.6, width * 0.28))
        viewer.pump()
        s = max(1.5, width * 0.8)
        jxx = smooth(jxx0, s); viewer.pump()
        jyy = smooth(jyy0, s); viewer.pump()
        jxy = smooth(jxy0, s); viewer.pump()
        theta = 0.5 * np.arctan2(2 * jxy, jxx - jyy) + math.pi / 2
        ox, oy = np.cos(theta).astype(np.float32), np.sin(theta).astype(np.float32)
        viewer.pump()

        err = cv2.cvtColor(cv2.absdiff(ref, canvas), cv2.COLOR_BGR2GRAY)
        # first two coarse layers are cheap: always cover densely so no canvas shows through
        spacing = max(2, int(width * (min(P["spacing"], 0.6) if li < 2 else P["spacing"])))
        err_s = cv2.blur(err, (spacing * 2 + 1, spacing * 2 + 1))
        viewer.pump()
        xs, ys, wfs, pfs, shades = make_candidates(
            h, w, spacing, err_s, face_limit, width, 0 if li == 0 else P["thr"], nrng)
        viewer.pump()

        for i in range(len(xs)):
            viewer.pump()                           # cheap; reacts to Esc / X within ~10 ms
            paint_stroke(canvas, grain, float(xs[i]), float(ys[i]), ref, ox, oy,
                         width * float(wfs[i]), len_w, lim, float(pfs[i]), float(shades[i]), h, w)
        stats["strokes"] += len(xs)

    if restore > 0 and face_boxes:                  # blend a little original sharpness into faces
        m = np.zeros((h, w), np.float32)
        for (fx, fy, fw, fh) in face_boxes:
            cv2.ellipse(m, (int(fx + fw / 2), int(fy + fh / 2)),
                        (int(fw * .55), int(fh * .65)), 0, 0, 360, 1.0, -1)
        m = cv2.GaussianBlur(m, (0, 0), max(2, short * 0.01))[..., None] * restore
        canvas[:] = np.clip(canvas + (img.astype(np.float32) - canvas) * m, 0, 255).astype(np.uint8)
    return canvas


def main(argv=None):
    ap = argparse.ArgumentParser(description="Oil pastel painting animation (live window)")
    ap.add_argument("image", nargs="?", default=None, help=f"input image (default: {DEFAULT_IMAGE})")
    ap.add_argument("--detail", type=int, choices=range(1, 6), default=DEFAULT_DETAIL,
                    metavar="1-5", help="speed/detail: 1 = fastest & roughest, 5 = slowest & finest "
                                        f"(default {DEFAULT_DETAIL})")
    ap.add_argument("--bg", choices=["black", "paper"], default="black")
    ap.add_argument("--grain", type=float, default=0.10, help="paper texture strength")
    ap.add_argument("--face-restore", type=float, default=0.35,
                    help="0-1: blend original detail back into detected faces")
    ap.add_argument("--no-faces", action="store_true")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--save", metavar="FILE.png", help="also save the finished painting")
    ap.add_argument("--no-window", action="store_true", help="render without a window (benchmarks/batch)")
    a = ap.parse_args(argv)

    path = find_image(a.image)
    img = load_image(path)
    h, w = img.shape[:2]
    print(f"{os.path.basename(path)}: {w}x{h} (original size kept), detail {a.detail}")

    nrng = np.random.RandomState(a.seed)
    grain = paper_grain(h, w, nrng)
    gmul = 1 + a.grain * (grain - 0.5) * 2          # paper-grain brightness multiplier
    gmul3 = np.ascontiguousarray(                   # 8-bit fixed point (128 = x1.0): fast
        np.repeat(np.clip(gmul * 128, 0, 255)[..., None], 3, axis=2).astype(np.uint8))
    viewer = NullViewer() if a.no_window else Viewer(img.shape, gmul3)

    stats = {"strokes": 0}
    t0 = time.perf_counter()
    try:
        faces = [] if a.no_faces else detect_faces(img, PRESETS[a.detail]["cascades"])
        print(f"faces found: {len(faces)}")
        viewer.pump()
        canvas = run(img, viewer, a.detail, a.bg, grain, nrng, faces, a.face_restore, stats)
        print(f"painted {stats['strokes']} strokes in {time.perf_counter() - t0:.1f}s")
        final = cv2.multiply(canvas, gmul3, scale=1 / 128.0)
        if a.save:
            cv2.imwrite(a.save, final)
            print("saved", a.save)
        viewer.finish()
    except Cancelled:
        print("cancelled")
    finally:
        if not a.no_window:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
