# video-shm-rpca: active-ROI selection and video-based OMA with a motion-aware Robust PCA

Small research prototype (Python, CPU only) on **vision-based structural health monitoring**. It covers three steps:
- select the image regions (ROIs) attached to a vibrating structure;
- separate structural motion from background, illumination changes, transient objects and noise;
- identify modal frequencies and mode shapes from the filtered video by Frequency Domain Decomposition (FDD).

Author: Oussama ALI ABBOU (M1 Traitement du signal et des images, Université de Poitiers; ingénieur d'État et master en IA et Data Science, ESI-SBA).
Status: personal exploratory project (December 2026), on simulated data.

## Key observation

Standard Principal Component Pursuit, D = L + S, is the usual tool for background/foreground separation in video surveillance. For a structure vibrating with a **small, sub-pixel to pixel amplitude**, the brightness change is, to first order, linear in the modal coordinates:

    I(x, t) ≈ I0(x) − ∇I0(x) · Σ_k q_k(t) φ_k(x)

As a result, the vibration is **low-rank** (about one component per mode, plus harmonics). PCP therefore puts the structural motion in **L**, not in S. Selecting "active" ROIs from the sparse part S picks up transient objects (a pedestrian, a bird) rather than the structure.

The prototype therefore uses a four-term model:

    D = B + M + S + E
    B : static background × global illumination (low-rank components aligned with the mean image)
    M : structural vibration (the remaining low-rank components, pseudo-periodic in time)
    S : sparse transients (non-structural moving objects)
    E : dense sensor noise

The steps are:
1. **Stable PCP** (D = L + S + E) solved with ADMM (`src/rpca.py`). The noise weight is set from a MAD estimate of σ: residuals smaller than 3σ go to E (Huber split), larger ones to S.
2. **Split of L** from its SVD. Components whose spatial singular vector correlates with the mean image (|ρ| > 0.9) form B; the others form M. M is then *debiased* by projecting (D − B) on its spatial subspace, which undoes the SVT shrinkage that otherwise attenuates weak, higher-order modes.
3. **Active ROIs**: per-ROI energy of M, thresholded with Otsu on a log scale (no tuning).
4. **OMA**: vertical displacement per active ROI from dense optical flow (Farneback) on the filtered video (mean + M), then FDD (SVD of the cross-spectral matrix). Peak frequencies are refined by parabolic interpolation. Mode shapes are compared to ground truth with MAC.

## Simulated data

`src/simulate.py` generates a 72×128 video at 50 fps (20 s) of an Euler-Bernoulli cantilever beam under ambient random excitation:
- the first two bending modes, at 2.00 Hz and 12.53 Hz, with 2 % damping, are driven by white noise, which gives pseudo-periodic responses as in operational modal analysis;
- the amplitude is about 1 px RMS at the tip;
- the scene is textured, with global illumination flicker and drift, Gaussian sensor noise, and an object crossing the scene.

Ground truth (frequencies, mode shapes, active-ROI mask) is available for evaluation.

## Results

Main case, σ = 0.03, 8×8 ROIs, 22 active ROIs out of 144 (`results/metrics.json`).

| Active-ROI selection | Precision | Recall | F1 | IoU |
|---|---|---|---|---|
| Raw temporal variance + Otsu | 0.55 | 0.77 | 0.64 | 0.47 |
| Raw temporal variance + 2-class GMM | 0.54 | 1.00 | 0.70 | 0.54 |
| Standard RPCA, energy of S + Otsu | 0.50 | 0.73 | 0.59 | 0.42 |
| **Proposed: energy of structural low-rank M + Otsu** | **1.00** | **1.00** | **1.00** | **1.00** |

![decomposition](results/fig1_decomposition.png)
![roi](results/fig2_roi_selection.png)

**Modal identification** (FDD on the active ROIs, main case):
- mode 1: 2.04 Hz (true 2.00 Hz), MAC 0.99;
- mode 2: 12.46 Hz (true 12.53 Hz), MAC 0.98.

Across the noise sweep:
- the mode-1 frequency error is below 0.1 %;
- the mode-2 frequency error is about 1.4 %, which is consistent with the estimation variance of a 20 s record at 2 % damping.

![fdd](results/fig3_fdd_spectrum.png)

**Robustness to noise** (σ from 0.01 to 0.10, one extra seed per level):
- Selection F1 of the proposed method stays between **0.94 and 1.00**.
- The baselines stay between 0.65 and 0.72; they are fooled by the transient object and by illumination changes.
- Selection from S degrades from 0.63 to 0.19 as noise grows.
- Filtering (mean + M) raises the mode-1 FDD peak SNR relative to the raw video by +0.1, +1.0, +2.8 and +8.2 dB at σ = 0.01, 0.03, 0.06 and 0.10.

![sweep](results/fig4_noise_sweep.png)

## Limitations and open questions

- **Higher modes at high noise.** At σ = 0.10 the weak second mode is not recovered from the filtered video: a spurious harmonic peak (about 3·f1) is selected instead. Norms and priors suited to pseudo-periodic motion, such as spectral sparsity of the temporal factors or a periodicity-aware penalty, look like the right direction for a principled B/M/S split. Today the split relies on a simple correlation rule.
- **Tensor model.** Reshaping the video to a matrix breaks spatial adjacency. A tensor RPCA (e.g. t-SVD) or a spatially structured sparsity on S (group norms over ROIs) should exploit the 3D cube better.
- **Motion extraction.** Farneback flow on 8-bit images is a basic choice. Phase-based motion estimation, or feeding the filtered video to subspace identification (SSI), would be natural next steps for OMA.
- **Data.** Everything here is simulated. Validation on real laboratory videos is the obvious next step; `run_video.py` already runs the same pipeline on any video file.

## Usage

    pip install -r requirements.txt
    python run_demo.py --quick                  # main experiment and figures (~2 min on a laptop CPU)
    python run_demo.py                          # plus the noise sweep (~8 min)
    python run_video.py my_video.mp4 --fps 60   # real video: active ROIs + FDD

## References

- E. J. Candès, X. Li, Y. Ma, J. Wright. *Robust Principal Component Analysis?* Journal of the ACM, 2011.
- Z. Lin, M. Chen, Y. Ma. *The Augmented Lagrange Multiplier Method for Exact Recovery of Corrupted Low-Rank Matrices.* 2010.
- Z. Zhou, X. Li, J. Wright, E. Candès, Y. Ma. *Stable Principal Component Pursuit.* ISIT 2010.
- T. Bouwmans, E. H. Zahzah. *Robust PCA via Principal Component Pursuit: A review for a comparative evaluation in video surveillance.* CVIU, 2014.
- R. Brincker, L. Zhang, P. Andersen. *Modal identification of output-only systems using frequency domain decomposition.* Smart Materials and Structures, 2001.
