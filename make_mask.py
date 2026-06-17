"""
make_mask.py — Build per-frame masks for a moving/changing watermark.

You draw one (or several) boxes around the watermark on the first frame.
An OpenCV CSRT tracker follows each box across every frame and writes a
white-on-black mask PNG per frame into <out_dir>. Those masks feed ProPainter.

Usage:
    python make_mask.py -i input.mp4 -o masks [--pad 6] [--static]

Controls in the selection window:
    - Drag a box around the watermark, press ENTER/SPACE to confirm.
    - Draw another box for a second watermark, or press ESC when done.

Flags:
    --pad N      Grow each box by N px (give the inpainter some context). Default 6.
    --static     Skip tracking; reuse the first-frame boxes for every frame
                 (use when the watermark never moves).
"""
import argparse
import os
import sys
import cv2
import numpy as np


def make_tracker():
    # CSRT is the most accurate built-in tracker; name differs across cv2 builds.
    for ctor in ("TrackerCSRT_create",):
        if hasattr(cv2, ctor):
            return getattr(cv2, ctor)()
    if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerCSRT_create"):
        return cv2.legacy.TrackerCSRT_create()
    raise RuntimeError(
        "TrackerCSRT not available. Install: pip install opencv-contrib-python"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--video", required=True, help="Input video path")
    ap.add_argument("-o", "--out", required=True, help="Output mask folder")
    ap.add_argument("--pad", type=int, default=6, help="Pad each box by N px")
    ap.add_argument("--static", action="store_true",
                    help="Reuse first-frame boxes for all frames (no tracking)")
    ap.add_argument("--frame", type=int, default=0,
                    help="Frame index to draw the box on (pick one where the "
                         "watermark is visible). Default 0.")
    ap.add_argument("--max_w", type=int, default=1400,
                    help="Max selection-window width in px (frame scales to fit).")
    ap.add_argument("--max_h", type=int, default=820,
                    help="Max selection-window height in px (frame scales to fit).")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"Could not open video: {args.video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Seek to the chosen frame so you can box the watermark where it's visible.
    if args.frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, frame = cap.read()
    if not ok:
        sys.exit(f"Could not read frame {args.frame}.")

    print("Draw a box around each watermark. ENTER/SPACE = confirm a box, "
          "ESC = done.")
    # Scale the displayed frame to fit the screen so a tall/large video doesn't
    # overflow. The selection runs on the scaled image; boxes are mapped back to
    # full resolution afterwards so the mask is always at native size.
    scale = min(args.max_w / W, args.max_h / H, 1.0)
    disp = cv2.resize(frame, (int(W * scale), int(H * scale))) if scale < 1.0 else frame
    win = "Select watermark(s) - ENTER per box, ESC to finish"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)          # resizable window
    cv2.resizeWindow(win, disp.shape[1], disp.shape[0])
    boxes_disp = cv2.selectROIs(win, disp, showCrosshair=False)
    cv2.destroyAllWindows()
    if len(boxes_disp) == 0:
        sys.exit("No box selected.")
    # Map boxes from display coords back to full-resolution coords.
    inv = 1.0 / scale
    boxes = [(int(x * inv), int(y * inv), int(w * inv), int(h * inv))
             for (x, y, w, h) in boxes_disp]

    os.makedirs(args.out, exist_ok=True)
    # Clear stale masks from a previous run so the count is always correct.
    for f in os.listdir(args.out):
        if f.lower().endswith(".png"):
            os.remove(os.path.join(args.out, f))
    pad = args.pad

    def write_mask(idx, rects):
        mask = np.zeros((H, W), dtype=np.uint8)
        for (x, y, w, h) in rects:
            x0 = max(0, int(x) - pad); y0 = max(0, int(y) - pad)
            x1 = min(W, int(x + w) + pad); y1 = min(H, int(y + h) + pad)
            mask[y0:y1, x0:x1] = 255
        # cv2.imwrite silently fails on non-ASCII (e.g. CJK) paths on Windows;
        # encode in memory and write the bytes ourselves so unicode paths work.
        ok, buf = cv2.imencode(".png", mask)
        if not ok:
            raise RuntimeError("PNG encode failed")
        buf.tofile(os.path.join(args.out, f"{idx:05d}.png"))

    if args.static:
        # Write a SINGLE mask. ProPainter replicates a 1-mask folder to the
        # exact frame count, so we never risk a frame/mask count mismatch.
        rects = [tuple(b) for b in boxes]
        write_mask(0, rects)
        cap.release()
        print(f"Wrote 1 static mask to {args.out} (auto-applied to all frames)")
        return

    trackers = []
    for b in boxes:
        t = make_tracker()
        t.init(frame, tuple(int(v) for v in b))
        trackers.append(t)

    idx = 0
    write_mask(idx, [tuple(b) for b in boxes])
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        rects = []
        for t in trackers:
            tok, box = t.update(frame)
            if tok:
                rects.append(box)
        write_mask(idx, rects)
        if idx % 50 == 0:
            print(f"  tracked {idx}/{total} frames")

    cap.release()
    print(f"Wrote {idx + 1} masks to {args.out}")


if __name__ == "__main__":
    main()
