"""Export a fitted model as a self-contained JSON that a dependency-free evaluator can run.

The portable file carries the design layout, coefficients, between-centre SD, a bootstrap sample,
Gauss-Hermite nodes, imputation means, evidence counts and the validation summary, so the consumer
(seldinger-planner) needs only the Python standard library.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math

from .model import COVARIATES, FAMILIES, GH_W, GH_X, REF, T_REF_MONTHS
from .storage import subdir

SCHEMA = "seldinger.occlusion-model.v1"
MAX_DRAWS = 200


def portable(fit: dict, validation: dict | None) -> dict:
    draws = fit.get("bootstrap_theta") or []
    out = {
        "schema": SCHEMA,
        "outcome": fit["outcome"],
        "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "dataset_sha256": fit["dataset_sha256"],
        "names": fit["names"],
        "beta": fit["beta"],
        "tau": math.exp(fit["log_tau"]),
        "bootstrap": [{"beta": th[:-1], "tau": math.exp(th[-1])} for th in draws[:MAX_DRAWS]],
        "covariates": COVARIATES,
        "families": FAMILIES,
        "family": fit["family"],
        "ref": REF,
        "t_ref_months": T_REF_MONTHS,
        "imputation_means": fit["imputation_means"],
        "gh_nodes": [float(x) for x in GH_X],
        "gh_weights": [float(w) for w in GH_W / GH_W.sum()],
        "evidence": {m: {k: v for k, v in e.items() if k != "pmids"} | {"example_pmids": e["pmids"][:10]}
                     for m, e in fit["evidence"].items()},
        "studies": fit["studies"],
        "rows": fit["rows"],
    }
    if validation:
        cv = validation["cv_full"]
        out["validation"] = {
            "study_grouped_cv": {k: cv[k] for k in ("rows", "aneurysms", "weighted_mae", "pi95_coverage", "calibration")},
            "treatment_only_baseline_mae": validation["cv_modality_only"]["weighted_mae"],
            "external_patient_level": validation.get("external_fd_patient_level"),
        }
    body = json.dumps(out, sort_keys=True)
    out["sha256"] = hashlib.sha256(body.encode()).hexdigest()
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outcome", default="complete", choices=["complete", "adequate"])
    a = ap.parse_args(argv)
    fit = json.loads((subdir("fits") / f"{a.outcome}.json").read_text())
    vpath = subdir("reports") / f"{a.outcome}-validation.json"
    val = json.loads(vpath.read_text()) if vpath.exists() else None
    out = portable(fit, val)
    path = subdir("fits") / f"planner-occlusion-{a.outcome}-v1.json"
    path.write_text(json.dumps(out))
    print(json.dumps({"path": str(path), "sha256": out["sha256"], "bytes": path.stat().st_size,
                      "draws": len(out["bootstrap"])}))


if __name__ == "__main__":
    main()
