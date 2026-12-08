"""Robust PCA solvers.

- rpca_ialm : Principal Component Pursuit, D = L + S (Candès et al., 2011), solved with the
  inexact augmented Lagrange multiplier method (Lin, Chen & Ma, 2010).
- stable_pcp : three-term decomposition D = L + S + E with a dense Gaussian noise term
  (in the spirit of Zhou et al., 2010), solved with ADMM:
      min ||L||_* + lam ||S||_1 + (nu/2) ||E||_F^2   s.t.  D = L + S + E
  With L fixed, the (S, E) split of a residual r is a Huber split: entries with
  |r| <= lam/nu go to the noise E, larger ones to the sparse motion S. We therefore set
  nu = lam / (k * sigma), so that residuals below k*sigma are treated as noise.
"""
import time
import numpy as np


def svt(X, tau):
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    s = np.maximum(s - tau, 0.0)
    r = int((s > 0).sum())
    return (U[:, :r] * s[:r]) @ Vt[:r], r


def shrink(X, tau):
    return np.sign(X) * np.maximum(np.abs(X) - tau, 0.0)


def estimate_noise_sigma(D):
    """Robust noise level from temporal first differences (MAD), D is pixels x frames."""
    d = np.diff(D, axis=1)
    return 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)


def rpca_ialm(D, lam=None, tol=1e-7, max_iter=300, verbose=False):
    m, n = D.shape
    lam = 1 / np.sqrt(max(m, n)) if lam is None else lam
    norm_two = np.linalg.norm(D, 2)
    Y = D / max(norm_two, np.abs(D).max() / lam)
    mu, rho = 1.25 / norm_two, 1.5
    mu_bar = mu * 1e7
    S = np.zeros_like(D)
    dn = np.linalg.norm(D)
    t0 = time.time()
    for it in range(max_iter):
        L, r = svt(D - S + Y / mu, 1 / mu)
        S = shrink(D - L + Y / mu, lam / mu)
        Z = D - L - S
        Y += mu * Z
        mu = min(mu * rho, mu_bar)
        err = np.linalg.norm(Z) / dn
        if verbose and it % 10 == 0:
            print(f"  it {it:3d} rank {r:3d} err {err:.2e}")
        if err < tol:
            break
    return L, S, dict(iters=it + 1, rank=r, time=time.time() - t0)


def stable_pcp(D, lam=None, sigma=None, k=3.0, tol=1e-7, max_iter=300, verbose=False):
    m, n = D.shape
    lam = 1 / np.sqrt(max(m, n)) if lam is None else lam
    sigma = estimate_noise_sigma(D) if sigma is None else sigma
    nu = lam / (k * sigma)
    norm_two = np.linalg.norm(D, 2)
    Y = D / max(norm_two, np.abs(D).max() / lam)
    mu, rho = 1.25 / norm_two, 1.5
    mu_bar = mu * 1e7
    S = np.zeros_like(D)
    E = np.zeros_like(D)
    dn = np.linalg.norm(D)
    t0 = time.time()
    for it in range(max_iter):
        L, r = svt(D - S - E + Y / mu, 1 / mu)
        S = shrink(D - L - E + Y / mu, lam / mu)
        E = mu * (D - L - S + Y / mu) / (nu + mu)
        Z = D - L - S - E
        Y += mu * Z
        mu = min(mu * rho, mu_bar)
        err = np.linalg.norm(Z) / dn
        if verbose and it % 10 == 0:
            print(f"  it {it:3d} rank {r:3d} err {err:.2e}")
        if err < tol:
            break
    return L, S, E, dict(iters=it + 1, rank=r, time=time.time() - t0, sigma=sigma, nu=nu)
