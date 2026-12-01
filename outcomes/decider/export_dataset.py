"""Export the evidence the released model learned from, as published on Hugging Face (seldingermed/aneurysm-occlusion-evidence).

    OUTCOMES_DATA_ROOT=... python -m outcomes.decider.export_dataset OUT_DIR

Writes:
  cohort_outcomes.jsonl  one row per reported cohort or subgroup outcome (publications and FDA SSED tables), each with
                         the verbatim source passage that contains its counts
  case_patients.jsonl    one row per patient from published case tables and case reports, with the source passage
  sources.csv            every source with its PubMed or FDA link
The patient set is exactly the one the training build uses (corpus plus harvest, one source per paper).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from ..storage import subdir
from . import patient_tables
from .build import merge_harvest

COHORT_FIELDS = ["source_id", "source_type", "year", "design", "multicenter", "arm", "modality", "device",
                 "subgroup_variable", "subgroup_value", "ruptured", "pct_ruptured", "mean_size_mm", "size_min_mm",
                 "size_max_mm", "pct_wide_neck", "pct_posterior", "pct_bifurcation", "location", "timepoint",
                 "months", "months_basis", "n", "complete_n", "complete_pct", "adequate_n", "adequate_pct",
                 "retreated_n", "scale", "retreatment_cohort", "origin", "quote"]
PATIENT_FIELDS = ["source_id", "case", "age", "sex", "location", "size_mm", "neck_mm", "dome_mm", "ruptured", "shape",
                  "treatment", "device", "outcomes", "evidence"]


def fda_url(doc: str) -> str:
    """FDA-P170032B -> https://www.accessdata.fda.gov/cdrh_docs/pdf17/P170032B.pdf"""
    name = doc.removeprefix("FDA-")
    return f"https://www.accessdata.fda.gov/cdrh_docs/pdf{name[1:3]}/{name}.pdf"


def source_type(pmid: str) -> str:
    return "fda_ssed" if str(pmid).startswith("FDA-") else "pubmed"


def source_url(pmid: str) -> str:
    return fda_url(pmid) if source_type(pmid) == "fda_ssed" else f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"


def cohort_row(r: dict) -> dict:
    out = {k: r.get(k) for k in COHORT_FIELDS if k not in ("source_id", "source_type")}
    return {"source_id": str(r["pmid"]), "source_type": source_type(r["pmid"]), **out}


def patient_row(p: dict) -> dict:
    return {"source_id": str(p["pmid"]), **{k: p.get(k) for k in PATIENT_FIELDS if k != "source_id"}}


def write_jsonl(path: Path, rows: list[dict]) -> str:
    text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=False) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode()).hexdigest()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    rows = json.loads((subdir("datasets") / "occlusion_rows.json").read_text())["rows"]
    pts = json.loads((subdir("datasets") / "patient_rows.json").read_text())["patients"]
    pts, _ = patient_tables.merge_enrichment(pts)
    pts, _ = merge_harvest(pts)
    cohorts = [cohort_row(r) for r in rows]
    patients = [patient_row(p) for p in pts]
    sums = {"cohort_outcomes.jsonl": write_jsonl(a.out / "cohort_outcomes.jsonl", cohorts),
            "case_patients.jsonl": write_jsonl(a.out / "case_patients.jsonl", patients)}
    ids = sorted({c["source_id"] for c in cohorts} | {p["source_id"] for p in patients})
    with open(a.out / "sources.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source_id", "source_type", "url"])
        for s in ids:
            w.writerow([s, source_type(s), source_url(s)])
    summary = {"cohort_rows": len(cohorts), "patients": len(patients), "sources": len(ids),
               "cohort_sources": len({c["source_id"] for c in cohorts}),
               "patient_sources": len({p["source_id"] for p in patients}),
               "fda_documents": sorted({c["source_id"] for c in cohorts if c["source_type"] == "fda_ssed"}),
               "sha256": sums}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
