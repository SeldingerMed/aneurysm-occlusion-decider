"""Head-to-head: the decider against published aneurysm occlusion prediction scores on the same patients.

    python -m outcomes.decider.published --version v4

Reads decider/<version>/published/frame.json (outcomes.decider.published_frame) and writes
decider/<version>/published/results.json plus a markdown table.

Every score is implemented from its primary paper (rules and sources in SCORES). A score is oriented so that a higher
value predicts occlusion before computing AUC. Variables a cohort does not record contribute zero points; each
cohort's available inputs are listed in AVAILABLE. Where a score needs side-branch involvement and the cohort has no
branch field, it is also run with an anatomical proxy (bifurcation or branch-origin location) and the better of the
two variants is reported, so the comparison favors the published score.

Endpoint: complete occlusion (and adequate, where a cohort has it) at each aneurysm's last angiographic follow-up,
the endpoint the published flow-diverter scores were derived on. The decider, TabPFN, gradient boosting and the
meta-regression are read at that same follow-up time.
"""
from __future__ import annotations

import argparse
import json
import math
import re

import numpy as np

from ..storage import subdir

LN = math.log


def _num(v):
    try:
        x = float(str(v).replace(",", ".").strip())
        return None if math.isnan(x) else x
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- per-cohort feature extraction

def features(rec: dict) -> dict:
    """Uniform patient fields from the cohort's own spreadsheet row (raw) and parsed aneurysm (an)."""
    c, raw, an = rec["cohort"], rec["raw"], rec["aneurysm"]
    f = {"size": an.get("size_mm"), "neck": an.get("neck_mm"), "age": an.get("age"),
         "male": None if an.get("sex") is None else an["sex"] == "male", "ruptured": an.get("ruptured"),
         "fusiform": an.get("shape") == "fusiform", "prior": bool(an.get("prior_treatment")),
         "smoker": an.get("smoker"), "branch": None, "branch_proxy": False, "pdr": None, "nr": None,
         "coil": False, "c6": False, "rr": an.get("immediate_class"), "months": float(rec["key"].split("|")[2])}
    if c == "ipd":
        seg = raw.get("Segment")
        f["c6"] = seg == 1                      # ophthalmic segment = C6 (Bouthillier)
        f["branch_proxy"] = seg in (2, 4)       # communicating / choroidal: aneurysm at a branch origin
        dhnw = _num(raw.get("DH:NW ratio"))
        f["fusiform"] = f["fusiform"] or (raw.get("DH:NW ratio") not in (None, "") and dhnw is None)
        fd = _num(raw.get("FD Diameter mm"))    # device sized to the parent artery
        if f["neck"] and fd:
            f["nr"] = f["neck"] / fd
    elif c == "fredjr":
        pv = re.findall(r"[\d.]+", str(raw.get("PV Size p/d, (mm)", "")))
        if len(pv) >= 2:
            p, d = float(pv[0]), float(pv[1])
            f["pdr"] = p / d if d else None
            if f["neck"]:
                f["nr"] = f["neck"] / ((p + d) / 2)
        f["coil"] = str(raw.get("Coil/ PTA", "N")).strip().upper().startswith("Y")
        loc = str(raw.get("Location", ""))
        f["branch_proxy"] = bool(re.search(r"bifur|Acom|ICA tip", loc, re.I))
        pres = str(raw.get("Clinical Presentation", "")).lower()
        f["prior"] = bool(re.search(r"regrowth|remnant|reperfusion|recanal", pres))
        f["ruptured"] = pres.startswith("initially sah") and not f["prior"]
    elif c.startswith("celik"):
        f["ruptured"] = False                   # not recorded; scored as unruptured
    elif c == "nambu":
        f["mrrc"] = {"1": 0, "2": 1, "3a": 2, "3b": 3}.get(str(raw.get("MRRC", "")).lower())
        f["ver"] = raw.get("VER")
        f["stent"] = bool(raw.get("stent"))
    return f


# what each cohort records, per variable the scores use (shown in the report's Methods)
AVAILABLE = {
    "ipd": "age, sex, smoking, size, neck, dome:neck (fusiform), ICA segment, device diameter (parent-artery proxy)",
    "fredjr": "size, neck, type (fusiform), parent-artery diameters proximal/distal, prior treatment, location, "
              "adjunctive coiling",
    "celik_post": "age, sex, size, neck, end-of-procedure Raymond-Roy class",
    "nambu": "age, sex, location, size, neck, rupture, balloon/stent assistance, end-of-procedure modified Raymond-Roy "
             "class (1, 2, 3a, 3b), volume embolization ratio, retreatment",
}


# ---------------------------------------------------------------- published scores (higher = predicts occlusion)

def _b(f, proxy):
    return bool(f["branch"]) if f["branch"] is not None else (f["branch_proxy"] if proxy else False)


def fdss(f, proxy=False):
    s = (f["age"] or 0) >= 60 if f["age"] is not None else 0
    s = int(s) + int((f["size"] or 0) >= 15) + int(_b(f, proxy))
    if f["rr"]:
        s += int(f["rr"])
    return -s


def dianes(f, proxy=False):
    s = 4 * bool(f["male"]) - 5 * f["prior"] - 8 * _b(f, proxy) - 5 * ((f["size"] or 0) > 8.9)
    if f["nr"] is not None and 1.1 < f["nr"] <= 1.8:
        s -= 2
    if f["pdr"] is not None and f["pdr"] > 1.3:
        s -= 4
    return s


def abc(f, proxy=False):
    a = f["age"]
    s = 0 if a is None else (0 if a < 60 else 1 if a < 70 else 2 if a < 80 else 3)
    s += 2 * _b(f, proxy) + (1 if f["smoker"] is False else 0)
    return -s


def maragkos(f, proxy=False):
    return -(LN(4.46) * ((f["age"] or 0) > 70) + LN(3.29) * ((f["size"] or 0) >= 15) + LN(2.89) * f["fusiform"])


def adeeb(f, proxy=False):
    return -(((f["age"] or 0) > 70) + (f["smoker"] is False) + (f["months"] < 12))


def premier(f, proxy=False):
    return -(LN(4.49) * (f["smoker"] is False) + LN(11.68) * _b(f, proxy) + LN(0.29) * f["c6"])


def ogilvy(f, proxy=False):
    rr = f["rr"] or 1
    return -(2 * ((f["size"] or 0) > 10) + 2 * bool(f["ruptured"]) - f.get("stent", False) + {1: 0, 2: 1, 3: 2}[rr])


def he2023(f, proxy=False):
    return -((f["size"] or 0) + 2 * ((f["rr"] or 1) >= 2) + 6 * bool(f["ruptured"]))


def aoki(f, proxy=False):
    # first-coil VER is not recorded; total VER >= first-coil VER, so total VER < 8% implies first-coil VER < 8%
    low_ver = f.get("ver") is not None and f["ver"] < 8
    return -(2 * bool(f["ruptured"]) + ((f["size"] or 0) >= 7) + 2 * ((f["rr"] or 1) >= 2) + 2 * low_ver)


def mrrc(f, proxy=False):
    return -f["mrrc"] if f.get("mrrc") is not None else -(f["rr"] or 1)


def raymond(f, proxy=False):
    return -(f["rr"] or 1)


SCORES = {
    "FDSS": (fdss, "Park 2017 J Neurointerv Surg, PMID 27760832: Raymond 1-3 + age>=60 + size>=15 mm + side branch",
             ("ipd", "fredjr")),
    "DIANES": (dianes, "Guedon 2021 J Neurointerv Surg, PMID 33219150 (Table 2): male +4, recanalization -5, side "
               "branch -8, diameter >8.9 mm -5, neck ratio 1.1-1.8 -2, parent-artery diameter ratio >1.3 -4",
               ("ipd", "fredjr")),
    "ABC": (abc, "Ramirez-Velandia 2024 World Neurosurg, PMID 39094933: age 60-69/70-79/>=80 = 1/2/3, branch 2, "
            "never smoker 1", ("ipd",)),
    "Maragkos (age, size, fusiform)": (maragkos, "Maragkos 2019 J Neurosurg, PMID 31026827: multivariable ORs "
                                       "age >70 4.46, size >=15 mm 3.29, fusiform 2.89", ("ipd", "fredjr")),
    "Adeeb (age, non-smoker, follow-up)": (adeeb, "Adeeb 2017 AJNR, PMID 28912285: age >70, non-smoker, follow-up "
                                           "<12 months (OR ~2 each)", ("ipd",)),
    "PREMIER (non-smoker, branch, C6)": (premier, "Hanel 2022 J Neurointerv Surg, PMID 34716215: adjusted ORs "
                                         "non-smoker 4.49, side branch 11.68, C6 0.29", ("ipd",)),
    "Ogilvy recanalization scale": (ogilvy, "Ogilvy 2015 Neurosurgery, PMID 25621984: size >10 mm 2, rupture 2, "
                                    "thrombus 2, stent -1, flow diversion -2, RR2 1, RR3 2", ("celik_post", "nambu")),
    "He 2023 recurrence model": (he2023, "He 2023 Front Neurol, PMID 38033770: Dmax + 2 x RR II/III + 6 x ruptured",
                                 ("celik_post", "nambu")),
    "Aoki 2025 recanalization score": (aoki, "Aoki 2025 J Stroke Cerebrovasc Dis, PMID 40311825: rupture 2, size "
                                       ">=7 mm 1, RR not class I 2, first VER <8% 2", ("celik_post", "nambu")),
    "End-of-procedure Raymond-Roy class": (raymond, "Raymond-Roy class alone (Mascitelli 2015 PMID 24898735; Lee "
                                           "2013 PMID 24003368)", ("celik_post", "nambu")),
    "Modified Raymond-Roy class (1, 2, 3a, 3b)": (mrrc, "Mascitelli 2015 J Neurointerv Surg, PMID 24898735: class "
                                                 "IIIb (contrast along the wall) recanalizes more than IIIa",
                                                 ("nambu",)),
}
NOT_COMPUTABLE = {
    "4F-FPS (Kang 2021, PMID 34434256)": "needs flow-jet, contrast filling and stasis on the post-deployment angiogram",
    "Pre-scope (Zhang 2026, PMID 42160839)": "point values not published in accessible text",
    "Bender 2019 (PMID 29600915)": "size coefficient unit not reported",
    "Musmar WEB calculator (PMID 39127463)": "coefficients not published; needs partial thrombosis",
    "Hemodynamic PED nomogram (Front Neurol 2026)": "needs CFD flow complexity and wall apposition",
}


# ---------------------------------------------------------------- evaluation

def auc(y, s) -> float | None:
    y, s = np.asarray(y), np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return None
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    allv = np.concatenate([pos, neg])[order]
    ranks = np.empty(len(allv))
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty(len(allv))
    r[order] = ranks
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def last_followup(records, cohort, outcome):
    best = {}
    for r in records:
        if r["cohort"] != cohort or not r["key"].startswith(outcome + "|"):
            continue
        m = float(r["key"].split("|")[2])
        if m <= 0:
            continue
        if r["pid"] not in best or m > float(best[r["pid"]]["key"].split("|")[2]):
            best[r["pid"]] = r
    return list(best.values())


def evaluate(records, cohort, outcome, n_boot=2000, seed=0):
    rows = last_followup(records, cohort, outcome)
    y = np.array([r["y"] for r in rows])
    feats = [features(r) for r in rows]
    cols = {"Decider v4": [r["decider"] for r in rows]}
    if all(r.get("tabpfn") is not None for r in rows):
        cols["TabPFN"] = [r["tabpfn"] for r in rows]
    for k in ("hgb", "meta"):
        if all(r.get(k) is not None for r in rows):
            cols[{"hgb": "Gradient boosting", "meta": "Meta-regression"}[k]] = [r[k] for r in rows]
    variant = {}
    for name, (fn, _, cohorts) in SCORES.items():
        if cohort not in cohorts:
            continue
        strict = [fn(f) for f in feats]
        proxy = [fn(f, proxy=True) for f in feats]
        a_s, a_p = auc(y, strict), auc(y, proxy)
        use_proxy = a_p is not None and (a_s is None or a_p > a_s) and proxy != strict
        cols[name] = proxy if use_proxy else strict
        variant[name] = "branch proxy" if use_proxy else "as published"
    rng = np.random.default_rng(seed)
    S = {k: np.asarray(v, float) for k, v in cols.items()}
    point = {k: float(auc(y, v) or 0.5) for k, v in S.items()}
    boots = {k: [] for k in S}
    diffs = {k: [] for k in S}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        ad = auc(yb, S["Decider v4"][idx])
        for k, v in S.items():
            a = auc(yb, v[idx])
            boots[k].append(a)
            diffs[k].append(ad - a)
    out = {"cohort": cohort, "outcome": outcome, "n": int(len(y)), "observed": float(y.mean()), "models": {}}
    for k in S:
        b, d = np.array(boots[k]), np.array(diffs[k])
        out["models"][k] = {"auc": point[k], "ci": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
                            "decider_minus": float(point["Decider v4"] - point[k]),
                            "diff_ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                            "p_decider_better": float((d > 0).mean()),
                            "variant": variant.get(k, "")}
    return out


TESTS = [("ipd", "complete", "Pipeline/Surpass, 127 ICA aneurysms (external): complete occlusion at follow-up"),
         ("fredjr", "complete", "FRED Jr, 155 distal aneurysms (external): complete occlusion (OKM D) at last follow-up"),
         ("fredjr", "adequate", "FRED Jr: adequate occlusion (OKM C-D) at last follow-up"),
         ("celik_post", "complete", "Basilar tip WEB/coil, 60 patients (external): complete occlusion at last "
                                    "follow-up, given end-of-procedure class"),
         ("celik_post", "adequate", "Basilar tip WEB/coil: adequate occlusion (RR 1-2) at last follow-up")]


def table(res, title) -> str:
    ms = sorted(res["models"].items(), key=lambda kv: -(kv[1]["auc"] or 0))
    lines = [f"### {title}", f"n = {res['n']}, observed rate {res['observed']:.0%}", "",
             "| Model | AUC [95% CI] | Decider minus model [95% CI] |", "|---|---|---|"]
    for k, m in ms:
        tag = f" ({m['variant']})" if m["variant"] == "branch proxy" else ""
        d = "" if k == "Decider v4" else f"{m['decider_minus']:+.2f} [{m['diff_ci'][0]:+.2f}, {m['diff_ci'][1]:+.2f}]"
        name = f"**{k}**" if k == "Decider v4" else k
        lines.append(f"| {name}{tag} | {m['auc']:.2f} [{m['ci'][0]:.2f}-{m['ci'][1]:.2f}] | {d} |")
    return "\n".join(lines)


NAMBU_TESTS = [("nambu", "adequate", "Nambu, 173 coiled aneurysms: no retreatment (decider: adequate occlusion "
                                      "at 12 months, given end-of-procedure class)"),
               ("nambu", "complete", "Nambu: no retreatment (decider: complete occlusion at 12 months)")]


def nambu_records(version: str = "v4") -> list[dict]:
    """Decider (three-seed v4 ensemble, v4 temperature) on the Nambu retreatment split from the v4e eval job."""
    from scipy.special import expit

    from .score import margins, read_jsonl
    ev = subdir(f"decider/{version}e")
    outs = sorted((ev / "results").glob("out-s*/logits_ft_nambu_retx.jsonl"))
    if not outs:
        return []
    ms = [margins(p) for p in outs]
    temp = json.loads((subdir(f"decider/{version}") / "scores-ens.json").read_text())["candidates"]["decider_ft"][
        "temperature"]
    recs = []
    for ex in read_jsonl(ev / "job" / "data" / "nambu_retx.jsonl"):
        for k, o in ex["obs"].items():
            m = float(np.mean([mm[ex["id"]][k] for mm in ms]))
            recs.append({"cohort": "nambu", "id": ex["id"], "pid": ex["id"].split("|")[1], "key": k, "y": o["y"],
                         "aneurysm": ex["aneurysm"], "raw": ex["raw"], "decider": float(expit(m / temp)),
                         "tabpfn": None, "meta": None, "hgb": None})
    return recs


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v4")
    a = ap.parse_args(argv)
    d = subdir(f"decider/{a.version}") / "published"
    records = json.loads((d / "frame.json").read_text())["records"]
    tests = list(TESTS)
    nr = nambu_records(a.version)
    if nr:
        records += nr
        tests += NAMBU_TESTS
    results = [evaluate(records, c, o) for c, o, _ in tests]
    (d / "results.json").write_text(json.dumps({"results": results, "scores": {k: v[1] for k, v in SCORES.items()},
                                                "not_computable": NOT_COMPUTABLE, "available": AVAILABLE}, indent=1))
    md = "\n\n".join(table(r, t) for r, (_, _, t) in zip(results, tests, strict=True))
    (d / "results.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
