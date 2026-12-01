"""Per-modality patient-level benchmark: the decider against the best published score for each device class.

    python -m outcomes.decider.benchmark --version v7 [--arm ens]

Test patients are every real patient the decider never trained on:
  papers / papers_post   verified patients from held-out papers (val + test PMIDs) of the open-access case-table
                         harvest, before treatment and given the end-of-procedure class
  nambu_retx             173 coiled aneurysms (retreatment), celik_post (basilar tip WEB/coil, given the class),
  fredjr                 155 FRED Jr aneurysms, ipd (127 Pipeline/Surpass aneurysms)
Endpoint: complete and adequate occlusion at each aneurysm's last angiographic follow-up (no retreatment for
Nambu). Published scores are those in outcomes.decider.published, implemented from their primary papers; each is
computed from the same patient fields the decider sees and is applied to the device class it was derived for.
Writes decider/<version>/benchmark/{results.json,results.md}.
"""
from __future__ import annotations

import argparse
import json
import math
import re

import numpy as np
from scipy.special import expit

from ..storage import subdir
from .published import SCORES, auc
from .score import margins, read_jsonl

LN = math.log
CLASS = {"coil": "coil", "BAC": "coil", "SAC": "SAC", "FD": "FD", "FD_coil": "FD", "WEB": "WEB",
         "intrasaccular_other": "WEB"}


def musmar(f, proxy=False):
    """Musmar 2024 (PMID 39127463), WEB adequate occlusion: neck OR 0.706/mm, partial thrombosis OR 0.135."""
    return LN(0.706) * (f["neck"] or 0) + LN(0.135) * bool(f.get("thrombosed"))


def cawe(f, proxy=False):
    """Jiang 2025 (PMID 40977123), recanalization after coiling/SAC, Table 4: size 3-4.9=0, 5-6.9=1, >=7=2;
    MRRC I=0 else 1; coiling alone=1, SAC=0; wall enhancement (MR vessel wall imaging) not recorded -> 0.
    Oriented so higher = occlusion."""
    sz = f["size"] or 0
    pts = (2 if sz >= 7 else 1 if sz >= 5 else 0) + (0 if f["rr"] in (1, "1") else 1 if f["rr"] else 0)
    return -(pts + (0 if f["stent"] else 1))


BY_CLASS = {
    "coil": ["Ogilvy recanalization scale", "He 2023 recurrence model", "Aoki 2025 recanalization score",
             "CAWE score", "End-of-procedure Raymond-Roy class"],
    "SAC": ["Ogilvy recanalization scale", "He 2023 recurrence model", "Aoki 2025 recanalization score",
            "CAWE score", "End-of-procedure Raymond-Roy class"],
    "FD": ["FDSS", "DIANES", "Maragkos (age, size, fusiform)", "ABC", "PREMIER (non-smoker, branch, C6)"],
    "WEB": ["Musmar WEB calculator", "End-of-procedure Raymond-Roy class"],
}
POST_ONLY = {"End-of-procedure Raymond-Roy class", "CAWE score"}
FNS = {k: v[0] for k, v in SCORES.items()} | {"Musmar WEB calculator": musmar, "CAWE score": cawe}


def features(ex: dict, key: str) -> dict:
    """Score inputs from the decider's own case state (identical information for every model)."""
    a = ex["aneurysm"]
    loc = str(a.get("location") or "")
    f = {"size": a.get("size_mm"), "neck": a.get("neck_mm"), "age": a.get("age"),
         "male": None if a.get("sex") is None else a["sex"] == "male", "ruptured": bool(a.get("ruptured")),
         "fusiform": a.get("shape") == "fusiform", "prior": bool(a.get("prior_treatment")),
         "smoker": a.get("smoker"), "branch": a.get("branch_involved"),
         "branch_proxy": bool(a.get("bifurcation")), "pdr": None, "nr": None, "coil": False,
         "c6": bool(re.search(r"(?i)ophthalm|paraclinoid|\bc6\b", loc)), "rr": a.get("immediate_class"),
         "months": float(key.split("|")[2]), "ver": a.get("packing_density_pct"),
         "stent": key.split("|")[1] == "SAC", "thrombosed": a.get("partially_thrombosed")}
    return f


def last_followup(examples: list[dict]) -> list[tuple[dict, str, int]]:
    out = []
    for ex in examples:
        for outcome in ("complete", "adequate"):
            ks = [k for k in ex["obs"] if k.startswith(outcome + "|") and float(k.split("|")[2]) > 0]
            if ks:
                k = max(ks, key=lambda k: float(k.split("|")[2]))
                out.append((ex, k, int(ex["obs"][k]["y"])))
    return out


def evaluate(items, preds: dict[str, dict], post: bool, n_boot=2000, seed=0) -> dict | None:
    y = np.array([t[2] for t in items])
    if len(y) < 15 or y.min() == y.max():
        return None
    cls = CLASS[items[0][1].split("|")[1]]
    cols = {m: np.array([p[(ex["id"], k)] for ex, k, _ in items]) for m, p in preds.items()
            if all((ex["id"], k) in p for ex, k, _ in items)}
    feats = [features(ex, k) for ex, k, _ in items]
    for name in BY_CLASS[cls]:
        if name in POST_ONLY and not post:
            continue
        fn = FNS[name]
        s = np.array([fn(f) for f in feats], float)
        p = np.array([fn(f, proxy=True) for f in feats], float)
        cols[name] = p if (auc(y, p) or 0) > (auc(y, s) or 0) else s
    rng = np.random.default_rng(seed)
    point = {k: auc(y, v) or 0.5 for k, v in cols.items()}
    boots: dict = {k: [] for k in cols}
    diffs: dict = {k: [] for k in cols}
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d0 = auc(y[i], cols["Decider"][i])
        for k, v in cols.items():
            a = auc(y[i], v[i])
            boots[k].append(a)
            diffs[k].append(d0 - a)
    best_pub = max((k for k in cols if k in FNS), key=lambda k: point[k], default=None)
    return {"n": int(len(y)), "events_not_occluded": int((1 - y).sum()), "observed": float(y.mean()),
            "best_published": best_pub,
            "models": {k: {"auc": point[k], "ci": [float(np.percentile(boots[k], 2.5)),
                                                   float(np.percentile(boots[k], 97.5))],
                           "decider_minus": float(point["Decider"] - point[k]),
                           "diff_ci": [float(np.percentile(diffs[k], 2.5)), float(np.percentile(diffs[k], 97.5))]}
                       for k in cols}}


SPLITS = {"papers": False, "papers_post": True, "nambu_retx": True, "celik_post": True, "fredjr": False, "ipd": False}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v7")
    ap.add_argument("--arm", default="ens")
    ap.add_argument("--folds", help="comma-separated fold versions (e.g. v8f0,...,v8f4): pool their held-out "
                                    "papers/papers_post patients into one cross-validated test set")
    a = ap.parse_args(argv)
    root = subdir(f"decider/{a.version}")
    roots = [subdir(f"decider/{v}") for v in a.folds.split(",")] if a.folds else [root]
    results = []
    for split, post in SPLITS.items():
        if a.folds and split not in ("papers", "papers_post"):
            continue
        data, preds = [], {}
        for r in roots:
            path = r / "data" / f"{split}.jsonl"
            lg = r / "results" / f"out-{a.arm}" / f"logits_ft_{split}.jsonl"
            if not path.exists() or not lg.exists():
                continue
            temp = json.loads((r / f"scores-{a.arm}.json").read_text())["candidates"]["decider_ft"]["temperature"]
            ext = json.loads((r / "external_preds.json").read_text()) if (r / "external_preds.json").exists() else {}
            d = read_jsonl(path)
            if split == "ipd" and "obs" not in d[0]:  # FD workbook rows: one complete-occlusion question each
                d = [{**ex, "obs": {next(iter(ex["request"]["questions"])): {"y": ex["occluded"]}}} for ex in d]
            md = margins(lg)
            preds.setdefault("Decider", {}).update(
                {(ex["id"], k): float(expit(md[ex["id"]][k] / temp)) for ex in d for k in ex["obs"]})
            for m in ("hgb", "tabpfn", "meta"):
                got = {(x["id"], x["key"]): x[m] for x in ext.get(split, []) if x.get(m) is not None}
                if got:
                    preds.setdefault({"hgb": "Gradient boosting", "tabpfn": "TabPFN", "meta": "Meta-regression"}[m],
                                     {}).update(got)
            data += d
        if not data:
            continue
        groups: dict = {}
        for ex, k, yv in last_followup(data):
            cls = CLASS.get(k.split("|")[1])
            if cls:
                groups.setdefault((cls, k.split("|")[0]), []).append((ex, k, yv))
        for (cls, outcome), items in sorted(groups.items()):
            r = evaluate(items, preds, post)
            if r:
                results.append({"split": split, "class": cls, "outcome": outcome, "post": post, **r})
    out = root / ("benchmark_cv" if a.folds else "benchmark")
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=1))
    lines = ["| Test set | Device | Outcome | n (not occluded) | Decider | Best published | Decider minus best "
             "[95% CI] |", "|---|---|---|---|---|---|---|"]
    for r in results:
        b = r["best_published"]
        m = r["models"]
        bp = f"{b} {m[b]['auc']:.2f}" if b else "none computable"
        dd = f"{m[b]['decider_minus']:+.2f} [{m[b]['diff_ci'][0]:+.2f}, {m[b]['diff_ci'][1]:+.2f}]" if b else ""
        lines.append(f"| {r['split']} | {r['class']} | {r['outcome']} | {r['n']} ({r['events_not_occluded']}) | "
                     f"{m['Decider']['auc']:.2f} | {bp} | {dd} |")
    (out / "results.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
