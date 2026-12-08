"""Synthetic video of a vibrating cantilever beam under ambient (operational) excitation.

The scene mimics a laboratory OMA set-up filmed by a fixed camera:
- a textured static background,
- a horizontal cantilever beam clamped on the left, whose vertical deflection is the
  superposition of its first two bending modes driven by band-limited random excitation
  (pseudo-periodic responses, as in operational modal analysis),
- nuisances: global illumination flicker/drift, sensor noise, and a transient object
  crossing the scene (non-structural motion).

The ground truth (modal frequencies, mode shapes, active ROI mask) is returned so that the
ROI selection and the modal identification can be evaluated quantitatively.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import lfilter

BETA_L = np.array([1.8751041, 4.6940911])  # cantilever eigenvalues (first two bending modes)


def cantilever_mode_shapes(x, length):
    """Euler-Bernoulli cantilever mode shapes, normalised to max |phi| = 1."""
    shapes = []
    for bl in BETA_L:
        b = bl / length
        sig = (np.cosh(bl) + np.cos(bl)) / (np.sinh(bl) + np.sin(bl))
        phi = np.cosh(b * x) - np.cos(b * x) - sig * (np.sinh(b * x) - np.sin(b * x))
        shapes.append(phi / np.abs(phi).max())
    return np.array(shapes)


def modal_response(f0, zeta, fs, n, rng):
    """Response of a damped SDOF oscillator to white noise (discrete resonator)."""
    w = 2 * np.pi * f0 / fs
    r = np.exp(-zeta * w)
    a = [1.0, -2 * r * np.cos(w * np.sqrt(1 - zeta ** 2)), r ** 2]
    e = rng.standard_normal(n + 500)
    q = lfilter([1.0], a, e)[500:]
    return q / q.std()


def simulate(H=72, W=128, T=400, fs=50.0, f1=2.0, zeta=0.02, rms=(1.0, 0.35),
             noise_sigma=0.03, flicker=0.04, distractor=True, seed=0):
    rng = np.random.default_rng(seed)
    f = np.array([f1, f1 * (BETA_L[1] / BETA_L[0]) ** 2])  # f2/f1 = 6.27 for a cantilever

    # --- static textured background (pillars + random texture)
    bg = gaussian_filter(rng.random((H, W)), 2.0)
    bg = 0.25 + 0.35 * (bg - bg.min()) / (np.ptp(bg) + 1e-12)
    bg[:, 4:12] = 0.75          # wall / clamp support
    bg[50:, 30:36] = 0.55       # a pillar
    bg[8:20, 70:100] *= 0.6     # a darker panel

    # --- beam geometry and modal motion
    y0, half_t = 34.0, 3.5
    x_clamp, x_tip = 12, 116
    xs = np.arange(W, dtype=float)
    on_beam = (xs >= x_clamp) & (xs <= x_tip)
    xb = np.clip(xs - x_clamp, 0, x_tip - x_clamp)
    phi = cantilever_mode_shapes(xb, x_tip - x_clamp) * on_beam   # (2, W)
    q = np.stack([rms[k] * modal_response(f[k], zeta, fs, T, rng) for k in range(2)])  # (2, T)
    defl = phi.T @ q            # (W, T) vertical deflection in pixels
    beam_tex = 0.85 + 0.08 * gaussian_filter(rng.standard_normal(W), 1.0)  # speckle along x

    yy = np.arange(H, dtype=float)[:, None]
    gain = 1 + flicker * np.sin(2 * np.pi * 0.7 * np.arange(T) / fs) + 0.02 * np.linspace(-1, 1, T)

    video = np.empty((H, W, T))
    alpha_stack = np.empty((H, W, T))
    for t in range(T):
        c = y0 + defl[:, t]                                   # centre line per column
        alpha = 1 / (1 + np.exp(-(half_t - np.abs(yy - c[None, :])) / 0.35))
        alpha *= on_beam[None, :]
        frame = bg * (1 - alpha) + beam_tex[None, :] * alpha
        if distractor and 120 <= t < 300:                      # object crossing the scene
            cx = int(5 + (t - 120) * (W - 15) / 180)
            frame[56:64, cx:cx + 8] = 0.08
        video[..., t] = gain[t] * frame + noise_sigma * rng.standard_normal((H, W))
        alpha_stack[..., t] = alpha

    gt_pixels = alpha_stack.std(axis=2) > 0.05                 # pixels moved by the structure
    truth = dict(freqs=f, phi=phi, q=q, x_clamp=x_clamp, x_tip=x_tip, y0=y0,
                 gt_pixels=gt_pixels, fs=fs, noise_sigma=noise_sigma)
    return video, truth


def roi_ground_truth(gt_pixels, roi=8, min_frac=0.05):
    H, W = gt_pixels.shape
    g = gt_pixels[:H // roi * roi, :W // roi * roi].reshape(H // roi, roi, W // roi, roi)
    return g.mean(axis=(1, 3)) > min_frac
