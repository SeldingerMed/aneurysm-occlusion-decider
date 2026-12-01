"""Training data for the aneurysm decision model, built from the verified literature rows.

Unit of training: one synthetic patient drawn from a published cohort, with one question per reported
(outcome, timepoint) of that cohort. Patients are sampled from what the paper reports about the cohort (size,
rupture, location, neck, device); covariates the paper does not report are left out of the state.

Labels: each cohort's observed rate y/n is spread over its sampled patients with the meta-regression teacher, fitted
on training studies only. For cohort rate r and teacher logits eta_i, the patient labels are
expit(eta_i + delta), with delta solved so that their mean equals the (continuity-corrected) observed rate. The
cohort therefore keeps its published outcome exactly, and patients within it differ only along covariates the
teacher has learned.

Splits are by study (PMID hash): every patient of a study lands in the same split.
"""
from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from ..fit import OUTCOMES, build_data, imputation_means
from ..model import COVARIATES, Design, Model
from .state import full_state, occlusion_question, question_key

GENERIC_LOCATIONS = {"", "mixed", "unknown", "various", "not reported", "none", "other"}
NOTE_SUBGROUPS = {"size": "Size group", "neck": "Neck group", "rupture": "Rupture group", "morphology": "Morphology",
                  "age": "Patient age group", "other": "Subgroup"}
SPLIT_BOUNDS = (80, 87)  # hash%100 < 80 train, < 87 val, else test
LOG_SIZE_SD = 0.45
N_CAP = 100


def split_of(pmid: str) -> str:
    h = int(hashlib.sha1(str(pmid).encode()).hexdigest(), 16) % 100
    return "train" if h < SPLIT_BOUNDS[0] else "val" if h < SPLIT_BOUNDS[1] else "test"


def cohort_key(r: dict) -> tuple:
    return (r["pmid"], r["modality"], r.get("subgroup_variable") or "", str(r.get("subgroup_value") or ""),
            r.get("device") or "", r.get("arm") or "")


def n_patients(n: int, lo: int = 4, hi: int = 24) -> int:
    return int(min(hi, max(lo, n // 4)))


@dataclass
class Teacher:
    """Meta-regression on training studies; gives patient-level logits for spreading cohort rates."""
    design: Design
    beta: np.ndarray
    imp: dict

    @classmethod
    def fit(cls, rows: list[dict], outcome: str) -> "Teacher":
        design = Design.build()
        imp = imputation_means(rows)
        m = Model(design).fit(build_data(rows, outcome, imp, design))
        return cls(design, np.asarray(m.beta, float), imp)

    def eta(self, modality: str, family: str, months: float, cov: dict) -> float:
        full = {c: (cov[c] if cov.get(c) is not None else self.imp[family][c]) for c in COVARIATES}
        return float(self.design.row(modality, months, months == 0, full) @ self.beta)


def _sample_size(r: dict, rng) -> float | None:
    mean = r.get("mean_size_mm")
    if mean and 0.5 < mean < 60:
        mu = math.log(mean) - LOG_SIZE_SD ** 2 / 2
        return float(np.clip(math.exp(rng.normal(mu, LOG_SIZE_SD)), 1.0, 45.0))
    lo, hi = r.get("size_min_mm"), r.get("size_max_mm")
    if (lo is not None and lo > 60) or (hi is not None and hi > 60):
        return None
    if lo is not None and hi is not None and hi > lo > 0:
        pass
    elif hi is not None and hi > 0 and lo is None:
        lo = max(1.0, hi / 4)
    elif lo is not None and lo > 0 and hi is None:
        hi = min(lo * 2.5, 45.0)
    else:
        return None
    return float(math.exp(rng.uniform(math.log(max(lo, 0.8)), math.log(max(hi, lo + 0.1)))))


def _binary(frac, rng) -> bool | None:
    if frac is None:
        return None
    if frac in (0.0, 1.0):
        return bool(frac)
    return bool(rng.random() < frac)


def sample_patient(r: dict, rng) -> tuple[dict, dict]:
    """(aneurysm dict for the state, teacher covariates). Unreported covariates stay None/absent."""
    cov = r["cov"]
    a: dict = {}
    s = _sample_size(r, rng)
    if s is not None:
        a["size_mm"] = round(s, 1)
    rup = _binary(cov.get("ruptured"), rng)
    if rup is not None:
        a["ruptured"] = rup
    post = _binary(cov.get("posterior"), rng)
    if post is not None:
        a["circulation"] = "posterior" if post else "anterior"
    bif = _binary(cov.get("bifurcation"), rng)
    if bif is not None:
        a["bifurcation"] = bif
    wn = _binary(cov.get("wide_neck"), rng)
    if wn is not None:
        a["wide_neck"] = wn
    loc = r.get("subgroup_value") if r.get("subgroup_variable") == "location" else r.get("location")
    if loc and str(loc).strip().lower() not in GENERIC_LOCATIONS:
        a["location"] = str(loc).strip()
    var = r.get("subgroup_variable")
    if var in NOTE_SUBGROUPS and r.get("subgroup_value"):
        a["notes"] = [f"{NOTE_SUBGROUPS[var]}: {r['subgroup_value']}"]
    tcov = {"log_size": math.log(a["size_mm"]) if "size_mm" in a else None,
            "ruptured": None if rup is None else float(rup), "posterior": None if post is None else float(post),
            "wide_neck": None if wn is None else float(wn), "bifurcation": None if bif is None else float(bif)}
    return a, tcov


def spread(rate: float, etas: np.ndarray) -> np.ndarray:
    """Shift teacher logits by one delta so the mean probability equals `rate` (bisection, monotone)."""
    lo, hi = -30.0, 30.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if expit(etas + mid).mean() < rate:
            lo = mid
        else:
            hi = mid
    return expit(etas + (lo + hi) / 2)


def device_of(r: dict) -> str | None:
    if r.get("subgroup_variable") == "device" and r.get("subgroup_value"):
        return str(r["subgroup_value"])
    return r.get("device") or None


def build_examples(rows: list[dict], teachers: dict[str, Teacher], seed: int = 0, k_override: int | None = None,
                   splits: set[str] | None = None) -> list[dict]:
    """One example per synthetic patient: its state, one question per observed (outcome, timepoint)."""
    groups: dict[tuple, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        groups[cohort_key(r)].append(i)
    out = []
    for key in sorted(groups, key=str):
        idx = groups[key]
        split = split_of(key[0])
        if splits is not None and split not in splits:
            continue
        rng = np.random.default_rng(int(hashlib.sha1(f"{seed}|{key}".encode()).hexdigest()[:12], 16))
        # descriptors: the row of the cohort with the most covariate information
        base = rows[max(idx, key=lambda i: sum(v is not None for v in rows[i]["cov"].values()))]
        n_max = max(rows[i]["n"] for i in idx)
        k = k_override or n_patients(n_max)
        pats = [sample_patient(base, rng) for _ in range(k)]
        asks = []  # (row index, outcome, target per patient)
        for i in idx:
            r = rows[i]
            for outcome, field in OUTCOMES.items():
                y = r.get(field)
                if y is None or r["n"] < 3:
                    continue
                y = min(y, r["n"])
                rate = (y + 0.5) / (r["n"] + 1.0)
                etas = np.array([teachers[outcome].eta(r["modality"], r["family"], float(r["months_model"]), tc)
                                 for _, tc in pats])
                asks.append((i, outcome, spread(rate, etas)))
        if not asks:
            continue
        cid = hashlib.sha1("|".join(map(str, key)).encode()).hexdigest()[:10]
        study = study_of(base)
        for j, (a, _) in enumerate(pats):
            qs, targets, weights, refs, obs = {}, {}, {}, {}, {}
            for i, outcome, p in asks:
                r = rows[i]
                qk = question_key(outcome, r["modality"], float(r["months_model"]))
                if qk in qs:  # same cohort, outcome and time reported twice: keep the larger row
                    if r["n"] <= rows[refs[qk]]["n"]:
                        continue
                qs[qk] = occlusion_question(outcome, r["modality"], float(r["months_model"]), device_of(r))
                targets[qk] = float(p[j])
                weights[qk] = float(r["weight"] * min(r["n"], N_CAP) / k)
                refs[qk] = i
                y = min(r[OUTCOMES[outcome]], r["n"])
                obs[qk] = {"y": int(y), "n": int(r["n"]), "w": float(r["weight"])}
            out.append({"id": f"{key[0]}|{cid}|{j}", "pmid": key[0], "split": split,
                        "cohort": "|".join(map(str, key)), "aneurysm": a, "study": study,
                        "request": {"state": full_state(a, study), "questions": qs},
                        "targets": targets, "weights": weights, "obs": obs, "row_index": refs})
    return out


def study_of(r: dict) -> dict:
    return {"design": r.get("design"), "multicenter": r.get("multicenter"), "year": r.get("year"),
            "scale": r.get("scale")}
