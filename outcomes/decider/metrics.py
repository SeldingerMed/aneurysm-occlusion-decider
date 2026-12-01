"""Scoring shared by every candidate (meta-regression, tabular, decider zero-shot and fine-tuned).

Literature rows: each held-out row is a cohort with y events of n. A candidate's row prediction is its mean
patient probability; rows are scored by binomial log-likelihood per aneurysm, n-weighted absolute error and the
calibration of observed on predicted logit. Patients (external cohort): log loss, Brier, AUC, calibration.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import expit, logit

EPS = 1e-4


def _c(p):
    return np.clip(np.asarray(p, float), EPS, 1 - EPS)


def auc(y, s) -> float | None:
    y, s = np.asarray(y), np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (len(pos) * len(neg)))


def logistic_recal(y, p) -> dict:
    """Calibration intercept and slope: logistic regression of y on logit(p) (Newton)."""
    y, lp = np.asarray(y, float), logit(_c(p))
    a, b = 0.0, 1.0
    for _ in range(100):
        q = expit(a + b * lp)
        g = np.array([(y - q).sum(), ((y - q) * lp).sum()])
        w = q * (1 - q)
        H = np.array([[w.sum(), (w * lp).sum()], [(w * lp).sum(), (w * lp * lp).sum()]]) + 1e-9 * np.eye(2)
        step = np.linalg.solve(H, g)
        a, b = a + step[0], b + step[1]
        if np.abs(step).max() < 1e-9:
            break
    # calibration-in-the-large: intercept with slope fixed at 1
    c = 0.0
    for _ in range(100):
        q = expit(c + lp)
        step = (y - q).sum() / max((q * (1 - q)).sum(), 1e-12)
        c += step
        if abs(step) < 1e-10:
            break
    return {"slope": float(b), "intercept": float(a), "citl": float(c)}


def patient_scores(y, p) -> dict:
    y, p = np.asarray(y, float), _c(p)
    out = {"n": int(len(y)), "observed": float(y.mean()), "mean_pred": float(p.mean()),
           "log_loss": float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()),
           "brier": float(((p - y) ** 2).mean()), "brier_null": float(((y.mean() - y) ** 2).mean()),
           "auc": auc(y, p)}
    out.update(logistic_recal(y, p))
    return out


def row_scores(y, n, w, p) -> dict:
    """y events of n per row, composite weight w, predicted rate p."""
    y, n, w, p = (np.asarray(v, float) for v in (y, n, w, p))
    p = _c(p)
    obs = y / n
    ww = n * w
    ll = w * (y * np.log(p) + (n - y) * np.log(1 - p))
    # saturated log-likelihood, so the deviance per aneurysm is comparable across candidates
    o = _c(obs)
    ll_sat = w * (y * np.log(o) + (n - y) * np.log(1 - o))
    x, yv = logit(p), logit(np.clip(obs, 0.5 / 1000, 1 - 0.5 / 1000))
    A = np.vstack([np.ones_like(x), x]).T
    W = np.diag(ww)
    coef = np.linalg.solve(A.T @ W @ A + 1e-9 * np.eye(2), A.T @ W @ yv)
    return {"rows": int(len(y)), "aneurysms": float((n * w).sum()),
            "nll_per_aneurysm": float(-ll.sum() / ww.sum()),
            "deviance_per_aneurysm": float(2 * (ll_sat - ll).sum() / ww.sum()),
            "weighted_mae": float((ww * np.abs(obs - p)).sum() / ww.sum()),
            "weighted_obs": float((ww * obs).sum() / ww.sum()), "weighted_pred": float((ww * p).sum() / ww.sum()),
            "calibration": {"intercept": float(coef[0]), "slope": float(coef[1])}}


def fit_temperature(margins, targets, weights, grid=None) -> float:
    """Temperature T minimising weighted cross-entropy of expit(margin / T) against soft targets."""
    m, t, w = (np.asarray(v, float) for v in (margins, targets, weights))
    grid = grid if grid is not None else np.exp(np.linspace(math.log(0.3), math.log(5.0), 400))
    best, best_t = math.inf, 1.0
    for T in grid:
        p = _c(expit(m / T))
        ce = -(w * (t * np.log(p) + (1 - t) * np.log(1 - p))).sum()
        if ce < best:
            best, best_t = ce, float(T)
    return best_t
