# Video Watermark Remover

Remove logos, watermarks, or burned-in text from video using AI video inpainting
([ProPainter](https://github.com/sczhou/ProPainter)). You mark the watermark once;
an OpenCV tracker follows it across frames, and ProPainter reconstructs the region
by borrowing real content from other frames + generative completion.

Tuned to run on **8 GB GPUs** (e.g. RTX 3060 Ti) at full output resolution.

![status](https://img.shields.io/badge/GPU-CUDA-blue) ![python](https://img.shields.io/badge/python-3.10%2B-green)

---

## How it works

```
 your video ──▶ make_mask.py ──▶ ProPainter ──▶ composite ──▶ <name>_clean.mp4
                (draw a box)      (inpaint)      (native, lossless +audio)
```

1. **Mask** — `make_mask.py` shows one frame; you drag a box around the watermark.
   - *Static* watermark → one mask, auto-applied to every frame.
   - *Moving* watermark → a CSRT tracker follows the box and writes a per-frame mask.
2. **Inpaint** — ProPainter removes the masked region on every frame and fills it
   using optical-flow propagation from neighbouring frames + a transformer.
3. **Composite** *(always)* — only the small inpainted **watermark region** is pasted
   back (feathered, and upscaled when processing was downscaled) onto the untouched
   full-resolution original. The result is re-encoded **losslessly** (x264 `-qp 0`), so
   everything outside the watermark stays pixel-perfect native — no whole-frame quality
   loss — and the original **audio track is preserved** (stream-copied back in).

---

## Install

Requires **Python 3.10+**, **ffmpeg** on PATH, and an **NVIDIA GPU with CUDA**.

```bash
# 1. clone this repo, then clone ProPainter inside it
git clone https://github.com/sczhou/ProPainter.git

# 2. install PyTorch with CUDA (match your CUDA version; example = cu118)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 3. install the rest
pip install opencv-contrib-python av addict einops scipy scikit-image \
            imageio-ffmpeg timm yapf matplotlib pyyaml requests
```

> **Use `opencv-contrib-python`, not `opencv-python`** — the CSRT tracker for moving
> watermarks lives in the contrib build. Don't install both.

ProPainter's model weights (~190 MB) download automatically on the first run.

---

## Usage

```bash
# static watermark (same spot the whole video)
python remove.py -i clip.mp4 --static

# pick a frame where the watermark is actually visible to draw the box
python remove.py -i clip.mp4 --static --frame 230

# moving watermark — tracker follows your box
python remove.py -i clip.mp4

# reuse an existing mask folder, skip drawing
python remove.py -i clip.mp4 --masks work/clip/masks
```

A window opens on the chosen frame: **drag a box** around the watermark → **Enter**
to confirm (draw more boxes for multiple watermarks) → **Esc** to start.
The result is written next to your input as `<name>_clean.mp4`.

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `-i, --video` | — | Input video |
| `--static` | off | Watermark never moves (single mask, no tracking) |
| `--frame N` | 0 | Draw the box on frame N (pick one where the watermark shows) |
| `--masks DIR` | — | Use existing per-frame masks, skip drawing |
| `--resize R` | 1.0 | Process at scale R; result is still composited to native res |
| `--pad N` | 6 | Grow the mask box by N px |
| `--subvideo N` | 30 | Sub-video window length (smaller = less VRAM) |
| `--neighbor N` | 6 | Local neighbour frames (smaller = less VRAM) |
| `--no-fp16` | off | Disable half precision |

`make_mask.py` also takes `--max_w` / `--max_h` to scale the selection window so a
tall video doesn't overflow your screen (the box maps back to full resolution).

---

## VRAM notes (important for 8 GB cards)

ProPainter holds **every frame's optical flow in VRAM at once**. On 8 GB, full
resolution overflows into shared system memory and the run slows ~10–20× (you'll see
the per-clip time climb from ~2 s to 100 s+). The fix is to lower the **processing**
resolution — and because the composite step pastes only the watermark region back onto
the native original and re-encodes losslessly, there is **no quality loss** outside the
watermark (only the small reconstructed patch is processed at reduced res):

```bash
python remove.py -i clip.mp4 --static --frame 230 --resize 0.5
```

Rule of thumb (RTX 3060 Ti, ~1160 px tall video, 265 frames):

| `--resize` | Optical-flow rate | Result |
|------------|-------------------|--------|
| `1.0` (native) | climbs to 100 s+/clip | spills — avoid |
| `0.5` | flat ~1.8 s/clip | **~90 s total** ✅ |

Watch the `[1/4] optical flow` rate when it starts: if it stays low and flat, you're
fitting in VRAM; if it keeps climbing, drop `--resize`. Close other GPU apps first.

---

## Tips & limitations

- **Draw on a frame where the watermark is visible** (`--frame N`) — boxing a blank
  area means you're guessing the position.
- Give the box a little margin; the inpaint blends better with context around it.
- Works on **visible overlays** (logos, captions, burned-in text). It does **not**
  remove invisible/forensic watermarks.
- Output is **lossless** (x264 `-qp 0`), so `<name>_clean.mp4` can be larger than the
  source — expected, and the price of not recompressing the untouched parts of the frame.
- Use only on content you own or have the rights to edit.

---

## Credits

Built on [ProPainter](https://github.com/sczhou/ProPainter) (Zhou et al., ICCV 2023).
Masking/tracking and the 8 GB-friendly pipeline are in `make_mask.py` / `remove.py`.
