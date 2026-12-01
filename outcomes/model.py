"""Binomial-normal meta-regression for angiographic occlusion after aneurysm treatment.

Each admitted row is an aggregate (y events out of n aneurysms) for one treatment group,
subgroup and timepoint of one study. The model is

    y_r ~ Binomial(n_r, p_r)
    logit p_r = x_r . beta + u_study,   u_study ~ N(0, tau^2)

fitted by maximum a posteriori (weak Gaussian prior on slopes) with the study random effect
integrated out by Gauss-Hermite quadrature. Rows from the same cohort at several timepoints get
composite-likelihood weight 1/k so one cohort is not counted k times; uncertainty comes from a
bootstrap over studies, which also absorbs remaining within-study correlation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

# Treatment families share covariate slopes; each modality gets its own intercept and time slope.
MODALITIES = ["coil", "BAC", "SAC", "FD", "FD_coil", "WEB", "intrasaccular_other", "clip", "coiling_unspecified"]
FAMILY = {"coil": "coiling", "BAC": "coiling", "SAC": "coiling", "coiling_unspecified": "coiling",
          "FD": "fd", "FD_coil": "fd", "WEB": "intrasaccular", "intrasaccular_other": "intrasaccular", "clip": "clip"}
FAMILIES = ["coiling", "fd", "intrasaccular", "clip"]
COVARIATES = ["log_size", "ruptured", "posterior", "wide_neck", "bifurcation"]
# reference values (covariates are centred on these)
REF = {"log_size": math.log(7.0), "ruptured": 0.0, "posterior": 0.0, "wide_neck": 0.5, "bifurcation": 0.3}
T_REF_MONTHS = 12.0


def time_feature(months: float) -> float:
    return math.log1p(months) - math.log1p(T_REF_MONTHS)


@dataclass
class Design:
    names: list[str]

    @classmethod
    def build(cls) -> "Design":
        names = [f"int:{m}" for m in MODALITIES] + [f"time:{m}" for m in MODALITIES]
        names += [f"imm:{f}" for f in FAMILIES]  # end-of-procedure offset beyond the log-time curve
        names += [f"{c}:{f}" for c in ("log_size",) for f in FAMILIES]
        names += [c for c in COVARIATES if c != "log_size"]
        return cls(names)

    def row(self, modality: str, months: float, immediate: bool, cov: dict[str, float]) -> np.ndarray:
        x = np.zeros(len(self.names))
        ix = {n: i for i, n in enumerate(self.names)}
        fam = FAMILY[modality]
        x[ix[f"int:{modality}"]] = 1.0
        x[ix[f"time:{modality}"]] = time_feature(months)
        if immediate:
            x[ix[f"imm:{fam}"]] = 1.0
        x[ix[f"log_size:{fam}"]] = cov["log_size"] - REF["log_size"]
        for c in COVARIATES[1:]:
            x[ix[c]] = cov[c] - REF[c]
        return x


@dataclass
class Data:
    X: np.ndarray
    y: np.ndarray
    n: np.ndarray
    w: np.ndarray
    study: np.ndarray  # integer study index per row
    study_ids: list[str]
    rows: list[dict] = field(default_factory=list)

    def subset_studies(self, keep: np.ndarray) -> "Data":
        """keep: array of study indices (may repeat for bootstrap)."""
        parts, new_sid = [], []
        for j, s in enumerate(keep):
            idx = np.flatnonzero(self.study == s)
            parts.append(idx)
            new_sid.append(np.full(len(idx), j))
        idx = np.concatenate(parts)
        return Data(self.X[idx], self.y[idx], self.n[idx], self.w[idx], np.concatenate(new_sid),
                    [self.study_ids[s] for s in keep], [self.rows[i] for i in idx] if self.rows else [])


GH_X, GH_W = np.polynomial.hermite_e.hermegauss(25)  # probabilists' Hermite: integrates against N(0,1)
GH_LOGW = np.log(GH_W / GH_W.sum())


class Model:
    def __init__(self, design: Design, prior_sd: float = 2.5, int_prior_sd: float = 10.0):
        self.design = design
        self.prior_sd = prior_sd
        self.int_prior_sd = int_prior_sd
        self.beta: np.ndarray | None = None
        self.log_tau: float | None = None

    # ---- likelihood -------------------------------------------------
    def _prior_prec(self) -> np.ndarray:
        return np.array([1 / self.int_prior_sd ** 2 if nm.startswith("int:") else 1 / self.prior_sd ** 2
                         for nm in self.design.names])

    def negpost(self, theta: np.ndarray, d: Data) -> tuple[float, np.ndarray]:
        beta, log_tau = theta[:-1], theta[-1]
        tau = math.exp(log_tau)
        eta = d.X @ beta  # (R,)
        lin = eta[:, None] + tau * GH_X[None, :]  # (R,K)
        p = expit(lin)
        logp = -np.logaddexp(0, -lin)
        log1mp = -np.logaddexp(0, lin)
        ll_rk = d.w[:, None] * (d.y[:, None] * logp + (d.n - d.y)[:, None] * log1mp)  # (R,K)
        S = len(d.study_ids)
        ll_sk = np.zeros((S, len(GH_X)))
        np.add.at(ll_sk, d.study, ll_rk)
        a = ll_sk + GH_LOGW[None, :]
        lse = logsumexp(a, axis=1)  # (S,)
        post = np.exp(a - lse[:, None])  # posterior weights over nodes per study
        resid = d.w[:, None] * (d.y[:, None] - d.n[:, None] * p)  # d ll_rk / d lin
        post_r = post[d.study]  # (R,K)
        g_beta = d.X.T @ (post_r * resid).sum(1)
        g_logtau = (post_r * resid * GH_X[None, :]).sum() * tau
        prec = self._prior_prec()
        nll = -lse.sum() + 0.5 * (prec * beta ** 2).sum() + 0.5 * (log_tau - math.log(0.7)) ** 2 / 1.0
        grad = np.concatenate([-g_beta + prec * beta, [-g_logtau + (log_tau - math.log(0.7))]])
        # constant binomial coefficients omitted (do not affect the fit)
        return float(nll), grad

    def fit(self, d: Data, theta0: np.ndarray | None = None) -> "Model":
        k = len(self.design.names)
        if theta0 is None:
            theta0 = np.zeros(k + 1)
            theta0[-1] = math.log(0.7)
        res = minimize(self.negpost, theta0, args=(d,), jac=True, method="L-BFGS-B",
                       options={"maxiter": 2000, "gtol": 1e-6})
        if not res.success and res.nit < 10:
            raise RuntimeError(f"fit failed: {res.message}")
        self.beta, self.log_tau = res.x[:-1], float(res.x[-1])
        self.opt = res
        return self

    @property
    def tau(self) -> float:
        return math.exp(self.log_tau)

    @property
    def theta(self) -> np.ndarray:
        return np.concatenate([self.beta, [self.log_tau]])

    # ---- prediction --------------------------------------------------
    def eta(self, X: np.ndarray) -> np.ndarray:
        return X @ self.beta

    def p_new_center(self, X: np.ndarray) -> np.ndarray:
        """Expected rate at a new, unknown centre (random effect integrated out)."""
        lin = self.eta(X)[:, None] + self.tau * GH_X[None, :]
        return (expit(lin) * (GH_W / GH_W.sum())[None, :]).sum(1)

    def p_typical_center(self, X: np.ndarray) -> np.ndarray:
        return expit(self.eta(X))

    def center_range(self, X: np.ndarray, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
        e = self.eta(X)
        return expit(e - z * self.tau), expit(e + z * self.tau)
