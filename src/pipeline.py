"""Active-ROI selection and video-based operational modal analysis (OMA).

Decomposition used here (motion-aware RPCA):
    D = L + S + E               (stable PCP, see rpca.py)
    L = B + M                    split of the low-rank part from its SVD:
        B : components whose spatial singular vector is aligned with the mean image
            (static background modulated by global illumination changes),
        M : remaining low-rank components = small-amplitude structural vibration
            (to first order, I(x, t) ~ I0(x) - grad I0(x) . sum_k q_k(t) phi_k(x),
            which is low-rank, so standard RPCA puts it in L, not in S).
    S : sparse, non-structural transients (objects crossing the scene)
    E : dense sensor noise

Active ROIs are those carrying the highest energy of M. The filtered video I0 + M is then
used for displacement extraction (optical flow) and Frequency Domain Decomposition (FDD).
"""
import numpy as np
import cv2
from scipy.signal import csd, find_peaks
from skimage.filters import threshold_otsu
from sklearn.mixture import GaussianMixture


# ------------------------------------------------------------------ ROI utilities
def roi_view(X, H, W, roi):
    """pixels x T  ->  (H/roi, roi, W/roi, roi, T)."""
    T = X.shape[-1]
    X = X.reshape(H, W, T)[:H // roi * roi, :W // roi * roi]
    return X.reshape(H // roi, roi, W // roi, roi, T)


def roi_energy(X, H, W, roi):
    Xc = X - X.mean(axis=1, keepdims=True)
    return (roi_view(Xc, H, W, roi) ** 2).mean(axis=(1, 3, 4))


def otsu_select(score):
    s = np.log10(score + 1e-12)
    return s > threshold_otsu(s.ravel())


def gmm_select(score, seed=0):
    s = np.log10(score + 1e-12).reshape(-1, 1)
    g = GaussianMixture(2, random_state=seed).fit(s)
    lab = g.predict(s)
    hi = np.argmax(g.means_.ravel())
    return (lab == hi).reshape(score.shape)


def selection_metrics(pred, gt):
    tp = int((pred & gt).sum()); fp = int((pred & ~gt).sum()); fn = int((~pred & gt).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    iou = tp / max(tp + fp + fn, 1)
    return dict(precision=prec, recall=rec, f1=f1, iou=iou, tp=tp, fp=fp, fn=fn)


# ------------------------------------------------------------------ low-rank split
def split_low_rank(L, D, corr_thr=0.9):
    """Split L into background/illumination B and structural motion M."""
    U, s, Vt = np.linalg.svd(L, full_matrices=False)
    r = int((s > 1e-8 * s[0]).sum())
    mean_img = D.mean(axis=1)
    corr = np.array([abs(np.corrcoef(U[:, k], mean_img)[0, 1]) for k in range(r)])
    is_bg = corr > corr_thr
    B = (U[:, :r][:, is_bg] * s[:r][is_bg]) @ Vt[:r][is_bg]
    # debiased motion part: project (D - B) on the structural spatial subspace, which undoes
    # the singular-value shrinkage of SVT (important for weak, higher-order modes)
    Um = U[:, :r][:, ~is_bg]
    M = Um @ (Um.T @ (D - B - (D - B).mean(axis=1, keepdims=True)))
    return B, M, dict(rank=r, corr=corr.round(3).tolist(), n_motion=int((~is_bg).sum()))


# ------------------------------------------------------------------ displacement + FDD
def to_u8(frames):
    lo, hi = np.percentile(frames, [0.5, 99.5])
    return np.clip((frames - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)


def roi_displacements(video, sel, roi):
    """Vertical displacement (pixels) per selected ROI, from dense optical flow
    (Farneback) between each frame and the temporal-mean reference frame."""
    H, W, T = video.shape
    lo, hi = np.percentile(video, [0.5, 99.5])
    u8 = lambda x: np.clip((x - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
    v8 = u8(video)
    ref = u8(video.mean(axis=2))
    idx = np.argwhere(sel)
    out = np.zeros((len(idx), T))
    for t in range(T):
        flow = cv2.calcOpticalFlowFarneback(ref, v8[..., t], None, 0.5, 2, 9, 5, 5, 1.1, 0)
        fy = flow[..., 1]
        for j, (i, k) in enumerate(idx):
            out[j, t] = fy[i * roi:(i + 1) * roi, k * roi:(k + 1) * roi].mean()
    return out - out.mean(axis=1, keepdims=True), idx


def fdd(signals, fs, nperseg=512):
    """Frequency Domain Decomposition: SVD of the cross-spectral density matrix."""
    n = signals.shape[0]
    f, _ = csd(signals[0], signals[0], fs=fs, nperseg=nperseg)
    G = np.zeros((len(f), n, n), dtype=complex)
    for i in range(n):
        for j in range(i, n):
            _, g = csd(signals[i], signals[j], fs=fs, nperseg=nperseg)
            G[:, i, j] = g
            G[:, j, i] = np.conj(g)
    sv1 = np.zeros(len(f)); u1 = np.zeros((len(f), n), dtype=complex)
    for k in range(len(f)):
        U, s, _ = np.linalg.svd(G[k])
        sv1[k] = s[0]; u1[k] = U[:, 0]
    return f, sv1, u1


def pick_modes(f, sv1, n_modes=2, fmin=1.0):
    band = f >= fmin
    pk, _ = find_peaks(np.log10(sv1 + 1e-20), prominence=0.5)
    pk = [p for p in pk if band[p]]
    pk = sorted(pk, key=lambda p: sv1[p], reverse=True)[:n_modes]
    return sorted(pk)


def refine_freq(f, sv1, p):
    """Parabolic interpolation of the log-spectrum around bin p (sub-bin frequency)."""
    if p <= 0 or p >= len(f) - 1:
        return f[p]
    a, b, c = np.log(sv1[p - 1:p + 2])
    delta = 0.5 * (a - c) / (a - 2 * b + c)
    return f[p] + delta * (f[1] - f[0])


def peak_snr_db(f, sv1, peaks, fmin=1.0, guard=0.6):
    band = f >= fmin
    mask = band.copy()
    for p in peaks:
        mask &= np.abs(f - f[p]) > guard
    floor = np.median(sv1[mask])
    return [10 * np.log10(sv1[p] / floor) for p in peaks]


def mac(a, b):
    a = np.real(a * np.exp(-1j * np.angle(a[np.argmax(np.abs(a))]))) if np.iscomplexobj(a) else a
    return float(np.abs(a @ b) ** 2 / ((a @ a) * (b @ b)))
