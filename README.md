# Oil Pastel Painter

Turn any photo into a live oil-pastel painting animation.

Solid, tapered pastel strokes appear on a dark canvas: big blocking strokes first, fine detail last, with paper grain showing through. Faces are detected and kept sharp. The animation plays in a resizable OpenCV window. No video file is written.

- The image is processed at its **original pixel size**. It is never resized or cropped.
- Pressing **Esc** or clicking the window's **X** stops immediately, even mid-stroke.
- A single `--detail` setting trades speed against fine detail.

---

## Requirements

- Python 3.8+
- OpenCV and NumPy

```bash
pip install opencv-python numpy
```

> Install **`opencv-python`**, not `opencv-python-headless`. The headless build has no window support, and the live preview needs one.

---

## Quick start

1. Put `oil_pastel.py` and your image in the same folder.
2. Run:

```bash
python oil_pastel.py
```

With no arguments it paints **`BTS.PNG`**. The script looks for it in the current folder first, then next to the script.

To paint a different image:

```bash
python oil_pastel.py my_photo.jpg
```

---

## Controls

| Action | Result |
|---|---|
| **Esc** | Stop rendering and close the window |
| Click the window's **X** | Same as Esc |
| Drag the window edges | Resize the preview (aspect ratio is kept) |

When painting finishes, the window stays open so you can look at the result. Press Esc or click X to close it.

The window opens at 85% of the image size. Change `WINDOW_SCALE` at the top of the script to alter this.

---

## Speed / detail control

Use `--detail` with a value from 1 to 5:

```bash
python oil_pastel.py --detail 1     # fastest, roughest
python oil_pastel.py --detail 3     # default, balanced
python oil_pastel.py --detail 5     # slowest, finest
```

| `--detail` | Brush sizes | Stroke density | Approx. time* | Look |
|:-:|:-:|---|:-:|---|
| 1 | 4 | Sparse | ~1.5 s | Rough sketch, still recognisable, faces softer |
| 2 | 5 | Fairly sparse | ~2.5 s | Clearly a painting |
| **3** | 6 | Balanced | **~5.5 s** | Default. Faces and details hold up well |
| 4 | 7 | Dense | ~11 s | Fine brushes everywhere |
| 5 | 7 | Densest | ~18 s | Finest result, slowest |

\*Measured on a 1200×900 image. Your times will vary with your CPU and image size.

Each step up does more real work: it adds finer brushes and/or places strokes more densely. It does not just change the playback speed.

**Make a setting permanent.** Edit `DEFAULT_DETAIL` at the top of `oil_pastel.py`.

**Create your own trade-off.** Edit the `PRESETS` table in the script:

| Key | Meaning | Effect of raising it |
|---|---|---|
| `layers` | How many brush sizes are used | More detail, slower |
| `spacing` | Stroke spacing, in brush widths | Sparser strokes, faster |
| `thr` | Only repaint where colour error exceeds this | Fewer strokes, faster |
| `cascades` | Number of face detectors to run | Fewer faces found, faster |

---

## All options

```
python oil_pastel.py [image] [options]
```

| Option | Default | Description |
|---|---|---|
| `image` | `BTS.PNG` | Input image (PNG, JPG, etc.) |
| `--detail 1-5` | `3` | Speed/detail trade-off (see above) |
| `--bg black\|paper` | `black` | Start on a black canvas or a warm paper colour |
| `--grain 0.10` | `0.10` | Paper texture strength. Higher means more visible grain |
| `--face-restore 0.35` | `0.35` | 0 to 1. Blends original sharpness back into detected faces |
| `--no-faces` | off | Turn off face detection |
| `--seed 3` | `3` | Random seed. Change it for a different stroke pattern |
| `--save out.png` | none | Also save the finished painting as a PNG |
| `--no-window` | off | Render without a window (batch use or benchmarking) |

### Examples

```bash
# Finer painting on paper-coloured canvas, saved to disk
python oil_pastel.py portrait.jpg --detail 4 --bg paper --save portrait_painted.png

# Stronger paper texture
python oil_pastel.py photo.png --grain 0.18

# Sharper faces
python oil_pastel.py group.jpg --face-restore 0.6

# No window: render and save only
python oil_pastel.py photo.jpg --no-window --save result.png
```

---

## How it works

1. **Layers, big to small.** The painting is built in up to 7 passes. Each pass uses a smaller brush than the last.
2. **Error-driven placement.** Each pass only paints where the canvas still differs from a blurred copy of your photo. The worst areas are painted first, so detailed regions appear earliest.
3. **Strokes follow the image.** Stroke direction comes from a structure tensor of the photo, so strokes run along edges and contours instead of across them. A stroke ends when the photo's colour changes too much along its path.
4. **Pastel texture.** Larger strokes are composited with a paper-grain mask, which breaks up their edges like dry pastel. Small strokes are drawn directly for speed. A global paper-grain multiplier is applied on top of everything.
5. **Face protection.** Faces are detected with OpenCV's Haar cascades. Inside a face, the brush size is capped so only fine strokes are used. A small amount of the original image is then blended back into the face area.

---

## Troubleshooting

**The window doesn't open, or you see "The function is not implemented".**
You have `opencv-python-headless` installed. Fix:
```bash
pip uninstall opencv-python-headless
pip install opencv-python
```

**"Image not found: BTS.PNG".**
Put the image in the folder you run the command from (or next to `oil_pastel.py`), or pass its path: `python oil_pastel.py path/to/image.png`.

**`faces found: 0` on a photo with faces.**
- Faces may be too small or turned away from the camera. Try `--detail 3` or higher, which runs more detectors.
- If your OpenCV install is missing its face-detector data files, face detection is skipped silently. Reinstalling `opencv-python` fixes this.
- Even without detected faces, the painting still works. Faces just get no special protection.

**The result is too rough.**
Raise `--detail` (try 4). For small faces, also raise `--face-restore`.

**It's too slow.**
Lower `--detail` (try 2), or use a smaller source image. Rendering time grows with the number of pixels.

**Esc seems slow to respond at the very start.**
Face detection runs once at startup and can't be interrupted. It takes a fraction of a second. After that, Esc and X respond within about 20 ms.

---

## Files

```
oil_pastel.py   the script (all settings are at the top of the file)
README.md       this file
BTS.PNG         your input image (not included)
```
