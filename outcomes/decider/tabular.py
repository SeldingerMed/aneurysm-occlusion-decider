"""Tabular baseline on identical training data: gradient boosting on the synthetic patients' structured fields.

Soft labels are used exactly: each (patient, question) enters twice, as a positive with weight w*p and as a
negative with weight w*(1-p). Missing covariates stay missing (NaN), which the model handles natively.
"""
from __future__ import annotations

import math

import numpy as np

from ..model import MODALITIES
from .state import MODALITY_TEXT

FEATURES = ["log_size", "ruptured", "posterior", "bifurcation", "wide_neck", "log_dome", "log_neck", "age", "female",
            "log1p_months", "immediate", "adequate", "immediate_class", "fusiform", "branch_involved",
            "prior_treatment", "smoker", "hypertension", "packing_density", "device_count"] + [f"m:{m}" for m in MODALITIES]


def features(a: dict, outcome: str, modality: str, months: float) -> list[float]:
    nan = math.nan

    def b(v):
        return nan if v is None else float(v)

    circ = a.get("circulation")
    neck = a.get("neck_mm")
    dome = a.get("dome_mm")
    wide = a.get("wide_neck")
    if wide is None and neck is not None:
        wide = neck >= 4 or (dome is not None and dome / neck < 2)
    x = [math.log(a["size_mm"]) if a.get("size_mm") else nan, b(a.get("ruptured")),
         nan if circ is None else float(circ == "posterior"), b(a.get("bifurcation")), b(wide),
         math.log(dome) if dome else nan, math.log(neck) if neck else nan,
         b(a.get("age")), nan if a.get("sex") is None else float(a["sex"] == "female"),
         math.log1p(months), float(months == 0), float(outcome == "adequate"), b(a.get("immediate_class")),
         nan if a.get("shape") is None else float(a["shape"] == "fusiform"), b(a.get("branch_involved")),
         b(a.get("prior_treatment")), b(a.get("smoker")), b(a.get("hypertension")),
         b(a.get("packing_density_pct")) if a.get("immediate_class") else nan,
         b(a.get("device_count")) if a.get("immediate_class") else nan]
    x += [float(modality == m) for m in MODALITIES]
    return x


def parse_key(key: str) -> tuple[str, str, float]:
    outcome, modality, months = key.split("|")
    if modality not in MODALITY_TEXT:
        raise ValueError(modality)
    return outcome, modality, float(months)


def design(examples: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X, y, w = [], [], []
    for ex in examples:
        for key, p in ex["targets"].items():
            o, m, t = parse_key(key)
            f = features(ex["aneurysm"], o, m, t)
            wt = ex["weights"][key]
            X += [f, f]
            y += [1, 0]
            w += [wt * p, wt * (1 - p)]
    return np.array(X, float), np.array(y), np.array(w, float)


def fit(examples: list[dict], seed: int = 0):
    """Columns never observed in training (e.g. dome or age, absent from the literature rows) are dropped."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    X, y, w = design(examples)
    keep = ~np.all(np.isnan(X), axis=0)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
                                         l2_regularization=1.0, random_state=seed)
    clf.fit(X[:, keep], y, sample_weight=w)
    clf.seldinger_keep_ = keep
    return clf


def predict(clf, a: dict, key: str) -> float:
    return predict_many(clf, [(a, key)])[0]


def predict_many(clf, items: list[tuple[dict, str]]) -> list[float]:
    if not items:
        return []
    X = np.array([features(a, *parse_key(k)) for a, k in items])[:, clf.seldinger_keep_]
    return [float(p) for p in clf.predict_proba(X)[:, 1]]
