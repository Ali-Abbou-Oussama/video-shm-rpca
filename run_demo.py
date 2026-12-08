"""End-to-end demo: synthetic vibrating beam -> RPCA decomposition -> active ROI selection
-> displacement extraction -> FDD modal identification, with quantitative evaluation.

Usage:  python run_demo.py            (main experiment + noise sweep, ~5 min on a laptop CPU)
        python run_demo.py --quick    (main experiment only)
"""
import sys, json, time, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "src")
from simulate import simulate, roi_ground_truth
from rpca import stable_pcp
from pipeline import (roi_energy, otsu_select, gmm_select, selection_metrics, split_low_rank,
                      roi_displacements, fdd, pick_modes, peak_snr_db, mac, refine_freq)

ROI = 8
OUT = "results"


def run_case(noise_sigma, seed=0, figures=False):
    video, tr = simulate(noise_sigma=noise_sigma, seed=seed, T=1000)
    H, W, T = video.shape
    fs = tr["fs"]
    D = video.reshape(-1, T)
    gt = roi_ground_truth(tr["gt_pixels"], ROI)

    L, S, E, info = stable_pcp(D)
    B, M, split = split_low_rank(L, D)

    scores = {
        "raw variance + Otsu": roi_energy(D, H, W, ROI),
        "raw variance + GMM": roi_energy(D, H, W, ROI),
        "standard RPCA (S energy) + Otsu": roi_energy(S, H, W, ROI),
        "proposed: structural low-rank M + Otsu": roi_energy(M, H, W, ROI),
    }
    sel = {}
    for name, sc in scores.items():
        sel[name] = gmm_select(sc) if "GMM" in name else otsu_select(sc)
    metrics = {name: selection_metrics(sel[name], gt) for name in sel}

    # --- OMA on the ROIs selected by the proposed method: raw vs filtered video
    chosen = sel["proposed: structural low-rank M + Otsu"]
    filtered = (D.mean(axis=1, keepdims=True) + M).reshape(H, W, T)
    oma = {}
    for tag, vid in [("raw video", video), ("filtered video (mean + M)", filtered)]:
        disp, idx = roi_displacements(vid, chosen, ROI)
        f, sv1, u1 = fdd(disp, fs)
        pk = pick_modes(f, sv1)
        snr = peak_snr_db(f, sv1, pk)
        xc = idx[:, 1] * ROI + ROI / 2
        xb = np.clip(xc - tr["x_clamp"], 0, tr["x_tip"] - tr["x_clamp"])
        from simulate import cantilever_mode_shapes
        phi_true = cantilever_mode_shapes(xb, tr["x_tip"] - tr["x_clamp"])
        res = []
        for p in pk:
            k = int(np.argmin(np.abs(tr["freqs"] - f[p])))
            fe = refine_freq(f, sv1, p)
            res.append(dict(f_est=float(fe), f_true=float(tr["freqs"][k]),
                            err_pct=float(100 * abs(fe - tr["freqs"][k]) / tr["freqs"][k]),
                            mac=mac(u1[p], phi_true[k]),
                            snr_db=float(snr[pk.index(p)])))
        oma[tag] = dict(modes=res, f=f, sv1=sv1)

    out = dict(noise_sigma=noise_sigma, sigma_est=float(info["sigma"]), rpca_time_s=info["time"],
               rpca_iters=info["iters"], rank_L=split["rank"], corr_with_mean=split["corr"],
               n_motion_components=split["n_motion"], n_gt_rois=int(gt.sum()), selection=metrics,
               oma={k: v["modes"] for k, v in oma.items()})

    if figures:
        make_figures(video, D, L, S, E, M, gt, sel, scores, oma, tr, H, W, T)
    return out


def make_figures(video, D, L, S, E, M, gt, sel, scores, oma, tr, H, W, T):
    t = 200  # frame with the distractor in view
    def fr(X): return X.reshape(H, W, T)[..., t]

    fig, ax = plt.subplots(2, 3, figsize=(13, 5.2))
    panels = [("Observed frame D", fr(D), "gray"),
              ("B: background x illumination", fr(L - M), "gray"),
              ("M: structural vibration (low-rank)", fr(M), "RdBu_r"),
              ("S: sparse transients", fr(S), "RdBu_r"),
              ("E: noise", fr(E), "RdBu_r"),
              ("Filtered frame (mean + M)", fr(D.mean(1, keepdims=True) + M), "gray")]
    for a, (title, img, cm) in zip(ax.ravel(), panels):
        if cm == "RdBu_r":
            v = np.abs(img).max() + 1e-12
            a.imshow(img, cmap=cm, vmin=-v, vmax=v)
        else:
            a.imshow(img, cmap=cm)
        a.set_title(title, fontsize=10); a.axis("off")
    fig.suptitle(f"Decomposition D = B + M + S + E (frame {t})")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig1_decomposition.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(1, 5, figsize=(17, 3.2))
    def overlay(a, mask, title, color):
        a.imshow(video[..., t], cmap="gray")
        hh, ww = mask.shape
        for i in range(hh):
            for k in range(ww):
                if mask[i, k]:
                    a.add_patch(plt.Rectangle((k * ROI - .5, i * ROI - .5), ROI, ROI, fill=False,
                                              ec=color, lw=1.2))
        a.set_title(title, fontsize=9); a.axis("off")
    overlay(ax[0], gt, "Ground-truth active ROIs", "lime")
    for a, (name, m) in zip(ax[1:], sel.items()):
        met = selection_metrics(m, gt)
        overlay(a, m, f"{name}\nF1={met['f1']:.2f}  IoU={met['iou']:.2f}", "red")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig2_roi_selection.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    for tag, st in [("raw video", "-"), ("filtered video (mean + M)", "-")]:
        ax.semilogy(oma[tag]["f"], oma[tag]["sv1"], st, label=tag, lw=1.4)
    for fk in tr["freqs"]:
        ax.axvline(fk, color="k", ls=":", lw=1)
    ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("1st singular value of CSD")
    ax.set_title("FDD on active-ROI displacements (dotted: true modal frequencies)")
    ax.set_xlim(0, 25); ax.legend(); fig.tight_layout()
    fig.savefig(f"{OUT}/fig3_fdd_spectrum.png", dpi=140); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    main_case = run_case(0.03, figures=True)
    print(json.dumps(main_case, indent=1))
    results = dict(main=main_case)
    if not args.quick:
        sweep = []
        for s in [0.01, 0.03, 0.06, 0.10]:
            for seed in [1]:
                r = run_case(s, seed=seed)
                sweep.append(r)
                print(f"sigma={s} seed={seed}: " + ", ".join(
                    f"{k.split(':')[0]} F1={v['f1']:.2f}" for k, v in r["selection"].items()))
        results["sweep"] = sweep
        plot_sweep(sweep)
    json.dump(results, open(f"{OUT}/metrics.json", "w"), indent=1)
    print(f"done in {time.time() - t0:.0f}s")


def plot_sweep(sweep):
    sig = sorted({r["noise_sigma"] for r in sweep})
    names = list(sweep[0]["selection"].keys())
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for n in names:
        ax[0].plot(sig, [np.mean([r["selection"][n]["f1"] for r in sweep if r["noise_sigma"] == s])
                         for s in sig], "o-", label=n)
    ax[0].set_xlabel("noise sigma (intensity, image in [0,1])"); ax[0].set_ylabel("ROI selection F1")
    ax[0].set_ylim(0, 1.05); ax[0].legend(fontsize=8); ax[0].set_title("Active-ROI selection vs noise")
    for tag in ["raw video", "filtered video (mean + M)"]:
        ax[1].plot(sig, [np.mean([r["oma"][tag][0]["snr_db"] for r in sweep
                                  if r["noise_sigma"] == s]) for s in sig], "o-", label=tag)
    ax[1].set_xlabel("noise sigma"); ax[1].set_ylabel("mode-1 peak SNR in FDD spectrum (dB)")
    ax[1].set_title("Mode-1 FDD peak SNR: raw vs filtered video"); ax[1].legend()
    fig.tight_layout(); fig.savefig(f"{OUT}/fig4_noise_sweep.png", dpi=140); plt.close(fig)


if __name__ == "__main__":
    main()
