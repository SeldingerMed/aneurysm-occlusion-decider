"""Predict angiographic occlusion for an aneurysm under each treatment option.

    python -m outcomes.predict --size 8 --months 12 --wide-neck --compare
    python -m outcomes.predict --modality FD --size 12 --months 6

Probabilities are expected rates for a centre drawn from the published literature (the study random effect
is integrated out). `ci95` is parameter uncertainty (study bootstrap); `centre_range95` is the spread
between centres. Covariates left unspecified take the average of the published series for that family.
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np
from scipy.special import expit

from .model import GH_W, GH_X, Design

LABELS = {"coil": "Coiling (unassisted)", "BAC": "Balloon-assisted coiling", "SAC": "Stent-assisted coiling",
          "coiling_unspecified": "Coiling (assistance not specified)", "FD": "Flow diverter",
          "FD_coil": "Flow diverter + coils", "WEB": "WEB device", "intrasaccular_other": "Other intrasaccular device",
          "clip": "Microsurgical clipping"}
COMPARE_SET = ["coil", "BAC", "SAC", "FD", "FD_coil", "WEB", "clip"]


class Predictor:
    def __init__(self, fit: dict):
        self.fit = fit
        self.design = Design(fit["names"])
        self.beta = np.array(fit["beta"])
        self.tau = math.exp(fit["log_tau"])
        self.draws = np.array(fit.get("bootstrap_theta") or [])
        self.imp = fit["imputation_means"]
        self.family = fit["family"]

    @classmethod
    def load(cls, path) -> "Predictor":
        with open(path) as f:
            return cls(json.load(f))

    def _x(self, modality, months, size_mm, ruptured, posterior, wide_neck, bifurcation):
        if modality not in self.family:
            raise ValueError(f"unknown modality {modality!r}; choose from {sorted(self.family)}")
        if months is None or months < 0 or months > 120:
            raise ValueError("months must be between 0 (end of procedure) and 120")
        if size_mm is not None and not 0.5 < size_mm < 60:
            raise ValueError("size_mm must be between 0.5 and 60")
        imp = self.imp[self.family[modality]]
        cov = {
            "log_size": math.log(size_mm) if size_mm else imp["log_size"],
            "ruptured": float(ruptured) if ruptured is not None else imp["ruptured"],
            "posterior": float(posterior) if posterior is not None else imp["posterior"],
            "wide_neck": float(wide_neck) if wide_neck is not None else imp["wide_neck"],
            "bifurcation": float(bifurcation) if bifurcation is not None else imp["bifurcation"],
        }
        imputed = [k for k, v in (("size_mm", size_mm), ("ruptured", ruptured), ("posterior", posterior),
                                  ("wide_neck", wide_neck), ("bifurcation", bifurcation)) if v is None]
        return self.design.row(modality, months, months == 0, cov), imputed

    @staticmethod
    def _p_new(eta, tau):
        return float((expit(eta + tau * GH_X) * (GH_W / GH_W.sum())).sum())

    def predict(self, modality: str, months: float = 12.0, size_mm: float | None = None, ruptured: bool | None = None,
                posterior: bool | None = None, wide_neck: bool | None = None, bifurcation: bool | None = None,
                bootstrap: bool = True) -> dict:
        x, imputed = self._x(modality, months, size_mm, ruptured, posterior, wide_neck, bifurcation)
        eta = float(x @ self.beta)
        out = {"modality": modality, "label": LABELS.get(modality, modality), "outcome": self.fit["outcome"],
               "months": months, "probability": self._p_new(eta, self.tau),
               "centre_range95": [float(expit(eta - 1.96 * self.tau)), float(expit(eta + 1.96 * self.tau))],
               "assumed_population_average_for": imputed}
        if bootstrap and len(self.draws):
            ps = [self._p_new(float(x @ th[:-1]), math.exp(th[-1])) for th in self.draws]
            out["ci95"] = [float(np.quantile(ps, 0.025)), float(np.quantile(ps, 0.975))]
        ev = self.fit["evidence"].get(modality, {})
        out["evidence"] = {"studies": ev.get("studies", 0), "aneurysms": ev.get("aneurysms_weighted", 0),
                           "example_pmids": ev.get("pmids", [])[:8]}
        return out

    def compare(self, months: float = 12.0, modalities=None, **kw) -> list[dict]:
        res = [self.predict(m, months, **kw) for m in (modalities or COMPARE_SET) if m in self.family]
        return sorted(res, key=lambda r: -r["probability"])

    def curve(self, modality: str, months=(0, 3, 6, 12, 24, 36), **kw) -> list[dict]:
        return [{"months": t, **{k: v for k, v in self.predict(modality, t, **kw).items() if k in ("probability", "ci95")}}
                for t in months]


def main(argv=None) -> None:
    from .storage import subdir
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outcome", default="complete", choices=["complete", "adequate"])
    ap.add_argument("--modality")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--months", type=float, default=12.0)
    ap.add_argument("--size", type=float)
    for flag in ("ruptured", "posterior", "wide-neck", "bifurcation"):
        g = ap.add_mutually_exclusive_group()
        g.add_argument(f"--{flag}", dest=flag.replace("-", "_"), action="store_true", default=None)
        g.add_argument(f"--no-{flag}", dest=flag.replace("-", "_"), action="store_false")
    a = ap.parse_args(argv)
    pr = Predictor.load(subdir("fits") / f"{a.outcome}.json")
    kw = dict(size_mm=a.size, ruptured=a.ruptured, posterior=a.posterior, wide_neck=a.wide_neck, bifurcation=a.bifurcation)
    res = pr.compare(a.months, **kw) if a.compare or not a.modality else pr.predict(a.modality, a.months, **kw)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
