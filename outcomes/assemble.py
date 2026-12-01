"""Turn verified extraction rows into a model-ready dataset.

Steps: verify every raw extraction against its abstract, derive covariates, choose one non-overlapping
partition per study/arm/timepoint (subgroup rows replace the overall row when they partition it),
and assign composite-likelihood weights for repeated timepoints of one cohort.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

from .model import FAMILY, MODALITIES
from .storage import subdir
from .verify import check_row, events, load_corpus

POSTERIOR_RE = re.compile(r"posterior|basilar|vertebr|pica|\bsca\b|\bpca\b|cerebell|vertebrobasilar", re.I)
ANTERIOR_RE = re.compile(r"anterior|\bica\b|carotid|\bmca\b|middle cerebral|acom|communicating|ophthalmic|"
                         r"paraclinoid|cavernous|\baca\b|pericallosal|pcom|supraclinoid|hypophyseal", re.I)
BIFURCATION_RE = re.compile(r"bifurcation|basilar (tip|apex|top)|\bmca\b|middle cerebral|acom|anterior communicating|"
                            r"carotid terminus|terminal|pericallosal", re.I)
SIDEWALL_RE = re.compile(r"sidewall|side-wall|paraclinoid|ophthalmic|cavernous|hypophyseal|pcom|posterior communicating|"
                         r"\bica\b(?! terminus)|vertebral|petrous", re.I)
SUBGROUP_PRIORITY = ["size", "rupture", "location", "neck", "device", "morphology", "age", "other"]


def _frac(pct):
    return None if pct is None else max(0.0, min(1.0, float(pct) / 100.0))


def size_mm(row: dict) -> float | None:
    if row.get("mean_size_mm"):
        return float(row["mean_size_mm"])
    lo, hi = row.get("size_min_mm"), row.get("size_max_mm")
    # bins are usually reported in mm; reject implausible bounds (e.g. volumes in mm^3)
    if lo is not None and lo > 60 or hi is not None and hi > 60:
        return None
    if lo is not None and hi is not None and hi > lo:
        return (lo + hi) / 2
    if hi is not None and lo is None:
        return 0.65 * hi
    if lo is not None and hi is None:
        return 1.3 * lo
    return None


def covariates(row: dict) -> dict[str, float | None]:
    cov: dict[str, float | None] = {}
    s = size_mm(row)
    cov["log_size"] = math.log(s) if s and 0.5 < s < 60 else None
    rup = row.get("ruptured")
    cov["ruptured"] = {"ruptured": 1.0, "unruptured": 0.0}.get(rup) if rup in ("ruptured", "unruptured") else _frac(row.get("pct_ruptured"))
    loc = " ".join(str(x) for x in (row.get("location"), row.get("subgroup_value") if row.get("subgroup_variable") == "location" else "") if x)
    post = _frac(row.get("pct_posterior"))
    if post is None and loc and not re.search(r"mixed|unknown|various", loc, re.I):
        if POSTERIOR_RE.search(loc) and not ANTERIOR_RE.search(loc):
            post = 1.0
        elif ANTERIOR_RE.search(loc) and not POSTERIOR_RE.search(loc):
            post = 0.0
    cov["posterior"] = post
    wn = _frac(row.get("pct_wide_neck"))
    if wn is None and row.get("subgroup_variable") == "neck" and row.get("subgroup_value"):
        v = str(row["subgroup_value"]).lower()
        wn = 1.0 if re.search(r"wide|broad|>\s*4|≥\s*4|>=\s*4", v) else 0.0 if re.search(r"narrow|<\s*4|small neck", v) else None
    cov["wide_neck"] = wn
    bif = _frac(row.get("pct_bifurcation"))
    if bif is None and loc and not re.search(r"mixed|unknown|various", loc, re.I):
        if BIFURCATION_RE.search(loc) and not SIDEWALL_RE.search(loc):
            bif = 1.0
        elif SIDEWALL_RE.search(loc) and not BIFURCATION_RE.search(loc):
            bif = 0.0
    cov["bifurcation"] = bif
    return cov


def _label(row: dict) -> str:
    return f"{row.get('subgroup_variable') or 'overall'}={row.get('subgroup_value') or ''}|{row.get('device') or ''}"


def select_partitions(rows: list[dict], dropped: list | None = None) -> list[dict]:
    """Within one (pmid, modality, timepoint, months) cell, pick the overall rows or one partitioning subgroup set.

    Overall rows for distinct devices (separate arms) are all kept; exact repeats are dropped. Every row not
    kept is appended to `dropped` with a reason.
    """
    cells = defaultdict(list)
    for r in rows:
        cells[(r["pmid"], r["modality"], r["timepoint"], r.get("months"))].append(r)
    keep = []
    for cell in cells.values():
        overall = [r for r in cell if not r.get("subgroup_variable")]
        by_var = defaultdict(list)
        for r in cell:
            if r.get("subgroup_variable"):
                by_var[r["subgroup_variable"]].append(r)
        # distinct overall arms (e.g. Pipeline and Surpass reported separately); exact repeats collapse
        arms, seen = [], set()
        for r in overall:
            key = (r.get("device"), r["n"], r.get("complete_events"), r.get("adequate_events"))
            if key in seen:
                if dropped is not None:
                    dropped.append(dict(r, reasons=["duplicate_overall_row"]))
                continue
            seen.add(key)
            arms.append(r)
        totals = {max((r["n"] for r in arms), default=0), sum(r["n"] for r in arms)} - {0}
        chosen = None
        for var in SUBGROUP_PRIORITY:
            grp = by_var.get(var)
            if not grp or len(grp) < 2:
                continue
            tot = sum(r["n"] for r in grp)
            if not totals or any(abs(tot - t) <= 0.1 * t for t in totals):
                chosen = grp
                break
        if chosen is None:
            chosen = arms
            if not overall and by_var:
                # subgroups that do not partition anything we know: keep the largest single variable set
                var = max(by_var, key=lambda v: sum(r["n"] for r in by_var[v]))
                chosen = by_var[var]
        if dropped is not None:
            kept_ids = {id(r) for r in chosen}
            dup_ids = {id(r) for r in overall} - {id(r) for r in arms}
            winner = (chosen[0].get("subgroup_variable") or "overall") if chosen else "none"
            dropped += [dict(r, reasons=["not_selected_partition"], kept_partition=winner) for r in cell
                        if id(r) not in kept_ids and id(r) not in dup_ids]
        keep += chosen
    return keep


NOT_INTRASACCULAR = re.compile(r"(?i)onyx|squid|phil\b|eclips|pulserider|pcon|comaneci|willis|covered|nautilus|stent")


def _paper_rows(pmid: str, paper: dict, source_text: str, src: dict, origin: str) -> tuple[list, list]:
    admitted, rejected = [], []
    rows = paper.get("rows") or []
    # identical cells with conflicting outcomes and no distinguishing label are ambiguous
    sig = defaultdict(list)
    for i, row in enumerate(rows):
        sig[(row.get("modality"), row.get("device"), row.get("subgroup_variable"), row.get("subgroup_value"),
             row.get("timepoint"), row.get("months"), row.get("n"))].append(i)
    ambiguous = {i for idx in sig.values() if len(idx) > 1 for i in idx}
    for i, row in enumerate(rows):
        v = check_row(row, source_text)
        reasons = list(v.reasons)
        if i in ambiguous:
            reasons.append("ambiguous_duplicate_cell")
        if row.get("retreatment_cohort"):
            reasons.append("retreatment_cohort")
        if row.get("modality") not in MODALITIES:
            reasons.append("modality_not_modelled")
        elif row.get("modality") == "intrasaccular_other" and NOT_INTRASACCULAR.search(str(row.get("device") or "")):
            reasons.append("modality_not_modelled")  # liquid embolics, covered stents, neck bridges are not flow disruptors
        rec = dict(row, pmid=pmid, year=src.get("year"), design=paper.get("design"),
                   multicenter=paper.get("multicenter"), origin=origin)
        if reasons:
            rejected.append(dict(rec, reasons=reasons))
            continue
        rec["n"] = int(rec["n"])
        rec["complete_events"] = events(rec, "complete")
        rec["adequate_events"] = events(rec, "adequate")
        rec["months_model"] = 0.0 if rec["timepoint"] == "immediate" else rec.get("months")
        rec["cov"] = covariates(rec)
        rec["family"] = FAMILY[rec["modality"]]
        admitted.append(rec)
    return admitted, rejected


def assemble(raw_dir: Path, corpus_path: Path, fulltext_dir: Path | None = None, fulltext_src: Path | None = None) -> dict:
    """Abstract extractions are the default; a paper's verified full-text rows replace its abstract rows."""
    corpus = load_corpus(corpus_path)
    admitted, rejected, papers = [], [], []
    ft_used = 0
    for f in sorted(raw_dir.glob("*.json")):
        if f.name.startswith("._"):  # exFAT AppleDouble sidecars
            continue
        j = json.loads(f.read_text())
        pmid, paper = j["pmid"], j["paper"]
        src = corpus.get(pmid)
        if src is None:  # stale extraction from an earlier corpus build
            papers.append({"pmid": pmid, "include": False, "reason": "pmid_not_in_corpus"})
            continue
        chosen_adm, chosen_rej, include = [], [], bool(paper.get("include"))
        if include:
            chosen_adm, chosen_rej = _paper_rows(pmid, paper, src["abstract"], src, "abstract")
        if fulltext_dir is not None and fulltext_src is not None:
            ff, fs = fulltext_dir / f"{pmid}.json", fulltext_src / f"{pmid}.json"
            if ff.exists() and fs.exists():
                fp = json.loads(ff.read_text())["paper"]
                if fp.get("include"):
                    text = json.loads(fs.read_text())["text"]
                    fa, fr = _paper_rows(pmid, fp, text, src, "fulltext")
                    if fa:
                        chosen_adm, chosen_rej, include = fa, chosen_rej + fr, True
                        ft_used += 1
        papers.append({"pmid": pmid, "include": include, "reason": paper.get("exclude_reason")})
        admitted += chosen_adm
        rejected += chosen_rej
    not_selected: list[dict] = []
    selected = select_partitions(admitted, not_selected)
    # follow-up rows without a stated time cannot be placed on the time axis
    not_selected += [dict(r, reasons=["followup_without_months"]) for r in selected if r["months_model"] is None]
    selected = [r for r in selected if r["months_model"] is not None]
    # composite-likelihood weight: one cohort observed at k timepoints counts once in total
    k = defaultdict(int)
    for r in selected:
        k[(r["pmid"], r["modality"], _label(r))] += 1
    for r in selected:
        r["weight"] = 1.0 / k[(r["pmid"], r["modality"], _label(r))]
    out = {"papers": papers, "rows": selected, "n_admitted_before_partition": len(admitted), "rejected": rejected,
           "papers_using_fulltext": ft_used, "not_selected": not_selected}
    out["sha256_rows"] = hashlib.sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest()
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="extractions/raw")
    args = ap.parse_args(argv)
    ds = assemble(subdir(args.raw), subdir("corpus") / "pubmed.jsonl", subdir("extractions/fulltext"), subdir("fulltext"))
    path = subdir("datasets") / "occlusion_rows.json"
    path.write_text(json.dumps(ds))
    from collections import Counter
    rc = Counter(x for r in ds["rejected"] for x in r["reasons"])
    print(json.dumps({"papers": len(ds["papers"]), "included_papers": sum(1 for p in ds["papers"] if p["include"]),
                      "admitted_rows": ds["n_admitted_before_partition"], "papers_using_fulltext": ds["papers_using_fulltext"], "selected_rows": len(ds["rows"]),
                      "studies": len({r["pmid"] for r in ds["rows"]}),
                      "by_modality": Counter(r["modality"] for r in ds["rows"]),
                      "rejected_rows": len(ds["rejected"]), "reject_reasons": rc.most_common(12),
                      "sha256_rows": ds["sha256_rows"], "path": str(path)}, default=str))


if __name__ == "__main__":
    main()
