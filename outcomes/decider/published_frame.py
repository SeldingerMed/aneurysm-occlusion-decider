"""Patient-level benchmark frame: raw cohort fields, observed outcomes, and every in-house model's prediction.

    python -m outcomes.decider.published_frame --version v4

Writes decider/<version>/published/frame.json: one record per (cohort, patient, question) with
  cohort, id, key (outcome|modality|months), y, raw (the cohort's own spreadsheet fields for that patient),
  and predictions from meta (meta-regression), hgb (gradient boosting), tabpfn and decider (selected ensemble).
Published scores are computed from `raw` by outcomes.decider.published and compared on exactly these rows.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from ..storage import subdir
from .ipd_open import FILES, _docx_tables
from .score import margins, read_jsonl


def _rows_xlsx(path: Path, sheet=None) -> list[tuple]:
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb[sheet] if sheet else wb[wb.sheetnames[0]]
    return [r for r in ws.iter_rows(values_only=True) if any(v is not None for v in r)]


def _records(rows: list[tuple]) -> dict[str, dict]:
    hdr = [str(h).strip() if h is not None else f"col{i}" for i, h in enumerate(rows[0])]
    return {str(r[0]): dict(zip(hdr, r)) for r in rows[1:] if r[0] is not None}


def raw_fields() -> dict[str, dict[str, dict]]:
    ipd = subdir("ipd")
    oc = ipd / "open-cohorts"
    fd = _records(_rows_xlsx(ipd / "fd_database.xlsx", "Demographics"))
    periop = _records(_rows_xlsx(ipd / "fd_database.xlsx", "Case & Periop metrics "))
    for k, r in fd.items():
        r.update({f"periop:{a}": b for a, b in (periop.get(k) or {}).items()})
    t1, t2, t3 = _docx_tables(oc / FILES["fredjr"])[:3]
    fj = {}
    for tab in (t1, t2, t3):
        hdr = tab[0]
        for r in tab[1:]:
            fj.setdefault(r[0], {}).update(dict(zip(hdr, r)))
    celik = _records(_rows_xlsx(oc / FILES["celik"]))
    return {"ipd": fd, "fredjr": fj, "celik": celik, "celik_post": celik}


def build(version: str) -> dict:
    root = subdir(f"decider/{version}")
    raw = raw_fields()
    ext = json.loads((root / "external_preds.json").read_text())
    res = root / "results"
    temps = {arm: json.loads((root / f"scores-{arm}.json").read_text())["candidates"]["decider_ft"]["temperature"]
             for arm in ("ens", "tabpfn")}
    out = []
    for split in ("ipd", "fredjr", "celik", "celik_post"):
        data = read_jsonl(root / "data" / f"{split}.jsonl")
        md = margins(res / "out-ens" / f"logits_ft_{split}.jsonl")
        mt = margins(res / "out-tabpfn" / f"logits_ft_{split}.jsonl")
        base = {(r["id"], r["key"]): r for r in ext.get(split, [])}
        for ex in data:
            pid = ex["id"].split("|")[1] if "|" in ex["id"] else ex["id"]
            obs = ex.get("obs") or {next(iter(ex["request"]["questions"])): {"y": ex["occluded"]}}
            for k, o in obs.items():
                b = base.get((ex["id"], k), {})
                out.append({"cohort": split, "id": ex["id"], "pid": pid, "key": k, "y": int(o["y"]),
                            "aneurysm": ex["aneurysm"], "raw": raw[split].get(pid, {}),
                            "decider": float(expit(md[ex["id"]][k] / temps["ens"])),
                            "tabpfn": float(expit(mt[ex["id"]][k] / temps["tabpfn"])),
                            "meta": b.get("meta"), "hgb": b.get("hgb")})
    # the FD cohort's baseline predictions live in baselines.json order, not external_preds
    return {"records": out}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v4")
    a = ap.parse_args(argv)
    root = subdir(f"decider/{a.version}")
    fr = build(a.version)
    d = root / "published"
    d.mkdir(exist_ok=True)
    (d / "frame.json").write_text(json.dumps(fr, default=str))
    by: dict = {}
    for r in fr["records"]:
        c = by.setdefault(r["cohort"], {"n": 0, "patients": set(), "raw_found": 0, "meta_missing": 0})
        c["n"] += 1
        c["patients"].add(r["pid"])
        c["raw_found"] += bool(r["raw"])
        c["meta_missing"] += r["meta"] is None
    print(json.dumps({k: {**v, "patients": len(v["patients"])} for k, v in by.items()}, indent=1))


if __name__ == "__main__":
    main()
