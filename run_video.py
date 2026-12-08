"""Apply the pipeline to a real video (e.g. a laboratory vibrating beam).

Usage:
    python run_video.py path/to/video.mp4 --fps 60 --scale 0.25 --max-frames 1500 --roi 8

Outputs (in results_video/): active-ROI map, FDD spectrum, and a JSON summary.
The video is converted to grayscale and downscaled to keep the SVDs tractable on a CPU.
"""
import sys, os, json, argparse
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "src")
from rpca import stable_pcp
from pipeline import (roi_energy, otsu_select, split_low_rank, roi_displacements, fdd,
                      pick_modes, refine_freq, peak_snr_db)


def load_video(path, scale, max_frames):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or None
    frames = []
    while len(frames) < max_frames:
        ok, fr = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255.0
        frames.append(cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
    cap.release()
    return np.stack(frames, axis=2), fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--scale", type=float, default=0.25); ap.add_argument("--max-frames", type=int, default=1500)
    ap.add_argument("--roi", type=int, default=8); ap.add_argument("--out", default="results_video")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    video, fps = load_video(a.video, a.scale, a.max_frames)
    fs = a.fps or fps
    H, W, T = video.shape
    print(f"video {H}x{W}x{T} @ {fs} fps")
    D = video.reshape(-1, T)
    L, S, E, info = stable_pcp(D, verbose=True)
    B, M, split = split_low_rank(L, D)
    print("low-rank split:", split)
    sel = otsu_select(roi_energy(M, H, W, a.roi))
    filtered = (D.mean(axis=1, keepdims=True) + M).reshape(H, W, T)
    disp, idx = roi_displacements(filtered, sel, a.roi)
    f, sv1, u1 = fdd(disp, fs)
    pk = pick_modes(f, sv1, n_modes=3)
    freqs = [float(refine_freq(f, sv1, p)) for p in pk]
    snr = peak_snr_db(f, sv1, pk)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].imshow(video[..., 0], cmap="gray")
    for i, k in idx:
        ax[0].add_patch(plt.Rectangle((k * a.roi - .5, i * a.roi - .5), a.roi, a.roi, fill=False, ec="r"))
    ax[0].set_title(f"Active ROIs ({len(idx)})"); ax[0].axis("off")
    ax[1].semilogy(f, sv1)
    for fr_ in freqs:
        ax[1].axvline(fr_, color="r", ls=":")
    ax[1].set_xlabel("Hz"); ax[1].set_title("FDD first singular value")
    fig.tight_layout(); fig.savefig(f"{a.out}/summary.png", dpi=140)
    json.dump(dict(shape=[H, W, T], fs=fs, rpca=dict(iters=info["iters"], time_s=info["time"]),
                   split=split, n_active_rois=int(len(idx)), modal_freqs_hz=freqs, peak_snr_db=snr),
              open(f"{a.out}/summary.json", "w"), indent=1)
    print("modal frequencies (Hz):", freqs)


if __name__ == "__main__":
    main()
