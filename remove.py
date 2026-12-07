"""
remove.py — One-command watermark removal: mask -> inpaint -> output video.

Pipeline:
    1. (unless --masks given) run make_mask.py so you draw the watermark box;
       a CSRT tracker follows it and writes per-frame masks.
    2. run ProPainter video inpainting with 8 GB-friendly defaults.
    3. copy the result next to your input as <name>_clean.mp4.

Examples:
    python remove.py -i clip.mp4
    python remove.py -i clip.mp4 --static          # watermark never moves
    python remove.py -i clip.mp4 --masks masks_dir # reuse existing masks
    python remove.py -i clip.mp4 --resize 0.7      # downscale if VRAM tight

Memory knobs (lower if you hit CUDA OOM):
    --resize 0.5         process at half resolution
    --subvideo 50        shorter sub-clips (default 80)
    --neighbor 6         fewer local frames (default 10)
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROP = os.path.join(HERE, "ProPainter")


def run(cmd, cwd=None):
    print(">>", " ".join(cmd))
    # Force UTF-8 child I/O so filenames with non-ASCII (e.g. CJK) chars don't
    # crash ProPainter's print() under a legacy Windows console codec.
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    r = subprocess.run(cmd, cwd=cwd, env=env)
    if r.returncode != 0:
        sys.exit(f"Step failed (exit {r.returncode}): {' '.join(cmd)}")


def count_frames(video):
    """Exact decoded frame count via pyav — matches ProPainter's torchvision
    (pyav) reader, unlike cv2's CAP_PROP_FRAME_COUNT estimate."""
    import av
    container = av.open(video)
    stream = container.streams.video[0]
    n = sum(1 for _ in container.decode(stream))
    container.close()
    return n


def reconcile_masks(mask_dir, n_frames):
    """Pad (repeat last) or trim per-frame masks so the count matches exactly
    what ProPainter will decode. Prevents IndexError / off-by-N mismatches."""
    import shutil as _sh
    masks = sorted(f for f in os.listdir(mask_dir) if f.lower().endswith(".png"))
    if len(masks) == n_frames or not masks:
        return
    if len(masks) < n_frames:
        last = os.path.join(mask_dir, masks[-1])
        for i in range(len(masks), n_frames):
            _sh.copyfile(last, os.path.join(mask_dir, f"{i:05d}.png"))
        print(f"  padded masks {len(masks)} -> {n_frames}")
    else:
        for f in masks[n_frames:]:
            os.remove(os.path.join(mask_dir, f))
        print(f"  trimmed masks {len(masks)} -> {n_frames}")


def _mux_audio(video_only, source, out_path):
    """Copy the source's audio track onto the (silent) processed video without
    re-encoding either stream -> audio stays bit-exact and it's near-instant.
    Falls back to the video-only file if the source has no audio or mux fails."""
    import imageio_ffmpeg
    try:
        import av
        c = av.open(source)
        has_audio = any(s.type == "audio" for s in c.streams)
        c.close()
    except Exception:
        has_audio = False
    if not has_audio:
        os.replace(video_only, out_path)
        return
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    for acodec in ("copy", "aac"):       # try lossless stream-copy, else re-encode audio
        cmd = [ff, "-y", "-i", video_only, "-i", source,
               "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
               "-c:a", acodec, "-shortest", out_path]
        if subprocess.run(cmd, capture_output=True).returncode == 0:
            os.remove(video_only)
            return
    os.replace(video_only, out_path)     # mux failed -> ship the video-only result


def composite_native(original, inpainted, mask_dir, out_path):
    """Keep the full-resolution original everywhere and overlay ONLY the
    inpainted watermark region (upscaled + feathered). Result is native
    resolution with just the masked corner reconstructed, so nothing else
    is softened by the downscale used for processing."""
    import glob
    import numpy as np
    import cv2
    import imageio.v2 as iio

    masks = sorted(glob.glob(os.path.join(mask_dir, "*.png")))
    if not masks:
        raise RuntimeError("no masks found for compositing")

    def load_mask(path, W, H):
        m = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
        if (m.shape[1], m.shape[0]) != (W, H):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
        m = cv2.dilate(m, np.ones((5, 5), np.uint8), iterations=2)
        m = cv2.GaussianBlur(m, (0, 0), sigmaX=4)      # feather the seam
        return (m.astype(np.float32) / 255.0)[..., None]

    rdr_o = iio.get_reader(original)
    rdr_i = iio.get_reader(inpainted)
    fps = rdr_o.get_meta_data().get("fps", 24)
    # Lossless x264 (-qp 0): outside the watermark box the composited frame is
    # byte-identical to the original, so a lossy re-encode would needlessly soften the
    # WHOLE untouched frame (the old quality=8 -> CRF 10 pass did exactly that).
    # -preset veryfast keeps it lossless AND faster than the old encoder. Audio is
    # muxed back after (this writer produces a silent track).
    tmp_out = out_path + ".noaudio.mp4"
    wtr = iio.get_writer(tmp_out, fps=fps, quality=None, macro_block_size=1,
                         output_params=["-qp", "0", "-preset", "veryfast"])
    static = len(masks) == 1
    mcache = None
    last_i = None
    for idx, fo in enumerate(rdr_o):
        try:
            fi = rdr_i.get_data(idx); last_i = fi
        except (IndexError, StopIteration):
            fi = last_i                                 # inpainted shorter: reuse last
        H, W = fo.shape[:2]
        if (fi.shape[1], fi.shape[0]) != (W, H):
            fi = cv2.resize(fi, (W, H), interpolation=cv2.INTER_LANCZOS4)
        if static:
            if mcache is None:
                mcache = load_mask(masks[0], W, H)
            m = mcache
        else:
            m = load_mask(masks[min(idx, len(masks) - 1)], W, H)
        out = fo.astype(np.float32) * (1 - m) + fi.astype(np.float32) * m
        wtr.append_data(np.clip(out, 0, 255).astype(np.uint8))
    wtr.close(); rdr_o.close(); rdr_i.close()
    _mux_audio(tmp_out, original, out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--video", required=True, help="Input video")
    ap.add_argument("--masks", help="Existing per-frame mask folder (skip drawing)")
    ap.add_argument("--static", action="store_true", help="Watermark never moves")
    ap.add_argument("--pad", type=int, default=6, help="Grow mask box by N px")
    ap.add_argument("--frame", type=int, default=0,
                    help="Frame to draw the box on (one where the watermark "
                         "is visible). Default 0.")
    ap.add_argument("--resize", type=float, default=1.0, help="Process resize ratio")
    # 8 GB-friendly defaults: small windows keep VRAM from overflowing into
    # shared system memory (which causes a ~10x slowdown). Raise for big GPUs.
    ap.add_argument("--subvideo", type=int, default=30, help="Sub-video length")
    ap.add_argument("--neighbor", type=int, default=6, help="Neighbor frame length")
    ap.add_argument("--no-fp16", action="store_true", help="Disable half precision")
    args = ap.parse_args()

    video = os.path.abspath(args.video)
    if not os.path.isfile(video):
        sys.exit(f"No such video: {video}")
    name = os.path.splitext(os.path.basename(video))[0]

    # Absolute path: inference runs with cwd=ProPainter, so a relative mask
    # path would resolve against the wrong directory.
    mask_dir = os.path.abspath(args.masks) if args.masks \
        else os.path.join(HERE, "work", name, "masks")
    if not args.masks:
        mask_cmd = [sys.executable, os.path.join(HERE, "make_mask.py"),
                    "-i", video, "-o", mask_dir, "--pad", str(args.pad),
                    "--frame", str(args.frame)]
        if args.static:
            mask_cmd.append("--static")
        run(mask_cmd)
        # Static masks are a single auto-replicated file; only per-frame
        # (tracked) masks need to be reconciled to the exact frame count.
        if not args.static:
            reconcile_masks(mask_dir, count_frames(video))

    out_root = os.path.join(HERE, "work", name, "out")
    inf = [sys.executable, "inference_propainter.py",
           "-i", video, "-m", mask_dir, "-o", out_root,
           "--subvideo_length", str(args.subvideo),
           "--neighbor_length", str(args.neighbor),
           "--mask_dilation", "4"]
    if args.resize != 1.0:
        inf += ["--resize_ratio", str(args.resize)]
    if not args.no_fp16:
        inf.append("--fp16")
    run(inf, cwd=PROP)

    produced = os.path.join(out_root, name, "inpaint_out.mp4")
    if not os.path.isfile(produced):
        sys.exit(f"Expected output not found: {produced}")
    final = os.path.join(os.path.dirname(video), f"{name}_clean.mp4")
    # Always composite (even at --resize 1.0): paste ONLY the inpainted watermark patch
    # onto the untouched original and re-encode losslessly. Copying inpaint_out.mp4
    # directly would ship ProPainter's whole-frame quality=7 (CRF 15) re-encode, which
    # softens the entire video.
    print("Compositing inpainted region onto full-res original (lossless)...")
    composite_native(video, produced, mask_dir, final)
    print(f"\nDone -> {final}")


if __name__ == "__main__":
    main()
