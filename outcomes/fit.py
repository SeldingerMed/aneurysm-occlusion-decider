"""Fit, validate and save the occlusion models.

Outputs (Training HD): fits/<outcome>.json with MAP parameters, between-centre SD, bootstrap draws,
imputation means and evidence counts; reports/<outcome>-validation.json with grouped cross-validation
and (for complete occlusion) the external flow-diverter patient-level check.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict

import numpy as np
from scipy.special import expit, logit

from .model import COVARIATES, FAMILY, MODALITIES, REF, Data, Design, Model
from .storage import subdir

OUTCOMES = {"complete": "complete_events", "adequate": "adequate_events"}


def imputation_means(rows: list[dict]) -> dict[str, dict[str, float]]:
    """Mean of each observed covariate per treatment family (n-weighted); fallback to REF."""
    out: dict[str, dict[str, float]] = {}
    for fam in set(FAMILY.values()):
        out[fam] = {}
        for c in COVARIATES:
            vals = [(r["cov"][c], r["n"]) for r in rows if r["family"] == fam and r["cov"].get(c) is not None]
            out[fam][c] = (sum(v * w for v, w in vals) / sum(w for _, w in vals)) if vals else REF[c]
    return out


def build_data(rows: list[dict], outcome: str, imp: dict, design: Design) -> Data:
    key = OUTCOMES[outcome]
    use = [r for r in rows if r.get(key) is not None and r["n"] >= 5]
    sids = sorted({r["pmid"] for r in use})
    six = {s: i for i, s in enumerate(sids)}
    X, y, n, w, st = [], [], [], [], []
    for r in use:
        cov = {c: (r["cov"][c] if r["cov"].get(c) is not None else imp[r["family"]][c]) for c in COVARIATES}
        X.append(design.row(r["modality"], float(r["months_model"]), r["timepoint"] == "immediate", cov))
        y.append(min(r[key], r["n"])); n.append(r["n"]); w.append(r["weight"]); st.append(six[r["pmid"]])
    return Data(np.array(X), np.array(y, float), np.array(n, float), np.array(w, float), np.array(st), sids, use)


def predictive_interval_hits(m: Model, d: Data, rng, sims: int = 400) -> np.ndarray:
    """Is each held-out row's observed count inside the central 95% of its predictive distribution?"""
    eta = m.eta(d.X)
    hits = np.zeros(len(d.y), bool)
    for i in range(len(d.y)):
        p = expit(eta[i] + m.tau * rng.standard_normal(sims))
        ys = rng.binomial(int(d.n[i]), p)
        lo, hi = np.quantile(ys, [0.025, 0.975])
        hits[i] = lo <= d.y[i] <= hi
    return hits


def calib(obs_p, pred_p, wts):
    """Weighted least-squares of observed logit on predicted logit (continuity-corrected)."""
    x = logit(np.clip(pred_p, 1e-4, 1 - 1e-4))
    yv = logit(np.clip(obs_p, 0.5 / 1000, 1 - 0.5 / 1000))
    W = np.diag(wts)
    A = np.vstack([np.ones_like(x), x]).T
    coef = np.linalg.solve(A.T @ W @ A, A.T @ W @ yv)
    return {"intercept": float(coef[0]), "slope": float(coef[1])}


def grouped_cv(rows, outcome, design, folds=10, seed=0, reduced=False):
    rng = np.random.default_rng(seed)
    sids = sorted({r["pmid"] for r in rows if r.get(OUTCOMES[outcome]) is not None})
    perm = rng.permutation(len(sids))
    fold_of = {sids[j]: i % folds for i, j in enumerate(perm)}
    obs, pred, nn, hits, mods = [], [], [], [], []
    for k in range(folds):
        tr = [r for r in rows if fold_of.get(r["pmid"], -1) != k]
        te = [r for r in rows if fold_of.get(r["pmid"], -1) == k]
        imp = imputation_means(tr)
        dtr, dte = build_data(tr, outcome, imp, design), build_data(te, outcome, imp, design)
        if len(dte.y) == 0:
            continue
        if reduced:  # baseline: modality intercepts only
            mask = np.array([nm.startswith("int:") for nm in design.names])
            dtr = Data(dtr.X * mask, dtr.y, dtr.n, dtr.w, dtr.study, dtr.study_ids)
            dte = Data(dte.X * mask, dte.y, dte.n, dte.w, dte.study, dte.study_ids)
        m = Model(design).fit(dtr)
        pred.append(m.p_new_center(dte.X)); obs.append(dte.y / dte.n); nn.append(dte.n)
        hits.append(predictive_interval_hits(m, dte, rng)); mods += [r["modality"] for r in dte.rows]
    obs, pred, nn, hits = map(np.concatenate, (obs, pred, nn, hits))
    w = nn / nn.sum()
    res = {"rows": int(len(obs)), "aneurysms": int(nn.sum()),
           "weighted_mae": float((w * np.abs(obs - pred)).sum()),
           "weighted_mean_obs": float((w * obs).sum()), "weighted_mean_pred": float((w * pred).sum()),
           "calibration": calib(obs, pred, nn), "pi95_coverage": float(hits.mean())}
    per = {}
    mods = np.array(mods)
    for mo in sorted(set(mods)):
        ix = mods == mo
        if ix.sum() >= 5:
            ww = nn[ix] / nn[ix].sum()
            per[mo] = {"rows": int(ix.sum()), "aneurysms": int(nn[ix].sum()),
                       "mae": float((ww * np.abs(obs[ix] - pred[ix])).sum()),
                       "obs": float((ww * obs[ix]).sum()), "pred": float((ww * pred[ix]).sum()),
                       "pi95_coverage": float(hits[ix].mean())}
    res["by_modality"] = per
    return res


def bootstrap(design, rows, outcome, base: Model, reps: int, seed=1):
    rng = np.random.default_rng(seed)
    imp = imputation_means(rows)
    d = build_data(rows, outcome, imp, design)
    S = len(d.study_ids)
    draws = []
    for b in range(reps):
        keep = rng.integers(0, S, S)
        db = d.subset_studies(keep)
        m = Model(design).fit(db, theta0=base.theta.copy())
        draws.append(m.theta.tolist())
    return draws


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (len(pos) * len(neg)))


FD_DEMO_COLUMNS = {"rupture": "Rupture", "dome": "Dome Height", "neck": "Neck Width", "size": "Largest Dimension"}
FD_FU_COLUMNS = {"months": "Months to FU 1", "occluded": "FU1 100% occluded?"}


def _columns(header, wanted: dict) -> dict:
    names = {str(h).strip(): i for i, h in enumerate(header) if h is not None}
    missing = [v for v in wanted.values() if v not in names]
    if missing:
        raise ValueError(f"FD cohort workbook is missing columns: {missing}")
    return {k: names[v] for k, v in wanted.items()}


def _num(x):
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def fd_cohort_rows(demo_rows: list, fu_rows: list) -> tuple[list[dict], dict]:
    """Patient records from the open FD workbook, columns resolved by header; unusable patients are counted."""
    if not demo_rows or not fu_rows:
        raise ValueError("FD cohort workbook sheet is empty")
    dc, fc = _columns(demo_rows[0], FD_DEMO_COLUMNS), _columns(fu_rows[0], FD_FU_COLUMNS)
    fu = {r[0]: r for r in fu_rows[1:] if r and r[0] is not None}
    out, excluded = [], defaultdict(int)
    for d in demo_rows[1:]:
        if not d or d[0] is None:
            continue
        f = fu.get(d[0])
        months = _num(f[fc["months"]]) if f else None
        occluded = f[fc["occluded"]] if f else None
        if months is None or occluded not in (0, 1):
            excluded["no_first_followup"] += 1
            continue
        size, neck, dome = _num(d[dc["size"]]), _num(d[dc["neck"]]), _num(d[dc["dome"]])
        rupture = d[dc["rupture"]]
        if size is None or not 0.5 < size < 60 or not 0 <= months <= 120:
            excluded["size_or_months_out_of_range"] += 1
            continue
        if rupture not in (0, 1):
            excluded["rupture_unknown"] += 1
            continue
        wide = None
        if neck is not None and neck > 0:
            if neck >= 4:
                wide = 1.0
            elif dome is not None:
                wide = 1.0 if dome / neck < 2 else 0.0
        out.append({"months": months, "occluded": int(occluded), "size_mm": size, "ruptured": bool(rupture),
                    "wide_neck": wide})
    return out, dict(excluded)


def external_fd_check(fit: dict) -> dict:
    """Patient-level check on the open Pipeline/Surpass cohort (Mendeley nzzx92ky6r v2, CC BY 4.0)."""
    import openpyxl
    from .predict import Predictor
    path = subdir("ipd") / "fd_database.xlsx"
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    patients, excluded = fd_cohort_rows(list(wb["Demographics"].iter_rows(values_only=True)),
                                        list(wb["FU"].iter_rows(values_only=True)))
    pr = Predictor(fit)
    ys, ps, months = [], [], []
    for p in patients:
        out = pr.predict(modality="FD", months=p["months"], size_mm=p["size_mm"], ruptured=p["ruptured"],
                         posterior=False, wide_neck=p["wide_neck"], bifurcation=False, bootstrap=False)
        ys.append(p["occluded"]); ps.append(out["probability"]); months.append(p["months"])
    if len(ys) < 10 or len(set(ys)) < 2:
        return {"source": "Mendeley Data 10.17632/nzzx92ky6r.2", "patients": len(ys), "excluded": excluded,
                "status": "not_evaluable"}
    ys, ps = np.array(ys), np.array(ps)
    lp = logit(np.clip(ps, 1e-4, 1 - 1e-4))
    # logistic recalibration slope via Newton
    a, b = 0.0, 1.0
    for _ in range(50):
        p = expit(a + b * lp)
        g = np.array([(ys - p).sum(), ((ys - p) * lp).sum()])
        H = np.array([[(p * (1 - p)).sum(), (p * (1 - p) * lp).sum()], [(p * (1 - p) * lp).sum(), (p * (1 - p) * lp * lp).sum()]])
        step = np.linalg.solve(H, g)
        a, b = a + step[0], b + step[1]
        if np.abs(step).max() < 1e-8:
            break
    return {"source": "Mendeley Data 10.17632/nzzx92ky6r.2 (CC BY 4.0), Pipeline vs Surpass, cervical-ICA tortuosity cohort",
            "patients": int(len(ys)), "excluded": excluded, "observed_complete": float(ys.mean()), "mean_predicted": float(ps.mean()),
            "median_months": float(np.median(months)), "auc": auc(ys, ps),
            "brier": float(((ps - ys) ** 2).mean()), "brier_null": float(((ys.mean() - ys) ** 2).mean()),
            "calibration_slope": float(b), "calibration_intercept_at_slope": float(a)}


def evidence(rows, outcome):
    key = OUTCOMES[outcome]
    use = [r for r in rows if r.get(key) is not None and r["n"] >= 5]
    by = defaultdict(lambda: {"studies": set(), "aneurysm_rows": 0, "followup_rows": 0})
    for r in use:
        e = by[r["modality"]]
        e["studies"].add(r["pmid"]); e["aneurysm_rows"] += r["n"] * r["weight"]
        e["followup_rows"] += r["timepoint"] == "followup"
    return {m: {"studies": len(v["studies"]), "aneurysms_weighted": round(v["aneurysm_rows"]),
                "followup_rows": v["followup_rows"], "pmids": sorted(v["studies"])} for m, v in by.items()}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outcome", choices=list(OUTCOMES), default="complete")
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--folds", type=int, default=10)
    args = ap.parse_args(argv)
    ds = json.loads((subdir("datasets") / "occlusion_rows.json").read_text())
    rows = ds["rows"]
    design = Design.build()
    imp = imputation_means(rows)
    d = build_data(rows, args.outcome, imp, design)
    t0 = time.time()
    m = Model(design).fit(d)
    fit = {"outcome": args.outcome, "names": design.names, "beta": m.beta.tolist(), "log_tau": m.log_tau,
           "imputation_means": imp, "ref": REF, "t_ref_months": 12.0, "modalities": MODALITIES, "family": FAMILY,
           "dataset_sha256": ds["sha256_rows"], "rows": int(len(d.y)), "studies": len(d.study_ids),
           "aneurysm_observations_weighted": float((d.n * d.w).sum()), "evidence": evidence(rows, args.outcome),
           "converged": bool(m.opt.success), "optimizer_message": str(m.opt.message)}
    fit["bootstrap_theta"] = bootstrap(design, rows, args.outcome, m, args.boot)
    path = subdir("fits") / f"{args.outcome}.json"
    path.write_text(json.dumps(fit))
    rep = {"outcome": args.outcome, "fit_path": str(path), "fit_seconds": round(time.time() - t0, 1),
           "tau": m.tau, "coefficients": dict(zip(design.names, map(float, m.beta))),
           "cv_full": grouped_cv(rows, args.outcome, design, args.folds),
           "cv_modality_only": grouped_cv(rows, args.outcome, design, args.folds, reduced=True)}
    if args.outcome == "complete":
        rep["external_fd_patient_level"] = external_fd_check(fit)
    (subdir("reports") / f"{args.outcome}-validation.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps({k: rep[k] for k in rep if k != "coefficients"}, indent=1)[:6000])


if __name__ == "__main__":
    main()
