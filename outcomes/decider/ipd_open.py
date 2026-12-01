"""Open patient-level cohorts (CC BY 4.0), turned into decider examples with real outcomes.

Every patient is one example whose questions carry the patient's own outcome (`obs` with n = 1), in the same request
format as the literature examples. Sources, licences and file hashes: ipd/open-cohorts/manifest.json.

* Nambu 2022 (PLOS ONE 10.1371/journal.pone.0261996): 173 coiled aneurysms, single centre. Modified Raymond-Roy class
  of the initial (end-of-procedure) angiogram. Unassisted, balloon-assisted or stent-assisted coiling.
* Umeda 2017 (PLOS ONE 10.1371/journal.pone.0190222): 37 unruptured aneurysms, unassisted coiling. Occlusion at the
  end of the procedure and at 6-12 month angiography (CO complete, NR neck remnant, BF body filling).
* Celik 2022 (Sci Rep 10.1038/s41598-022-15113-w): 75 unruptured basilar tip aneurysms, WEB vs coiling (with or
  without stent). Raymond-Roy class at the end of the procedure, at mid-term and at long-term follow-up.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ..fit import _num
from .state import full_state, occlusion_question, question_key

FILES = {"nambu": "nambu2022_pone.0261996.s001.xlsx", "umeda": "umeda2017_pone.0190222.s001.xlsx",
         "celik": "celik2022_s41598-022-15113-w_MOESM1.xlsx", "fredjr": "kocer2021_fneur.2021.722183_Data_Sheet_1.docx"}
STUDY = {
    "nambu": {"design": "retrospective", "multicenter": False, "year": 2022, "scale": "RR", "pmid": "36129919"},
    "umeda": {"design": "retrospective", "multicenter": False, "year": 2017, "scale": "RR", "pmid": "29284057"},
    "celik": {"design": "retrospective", "multicenter": False, "year": 2022, "scale": "RR", "pmid": "35764798"},
    "fredjr": {"design": "retrospective", "multicenter": True, "year": 2021, "scale": "OKM", "pmid": "34659086"},
}

# Nambu "Location 1" codes -> (text, bifurcation or None)
NAMBU_LOC = {
    "IC-PC": ("internal carotid artery, posterior communicating segment", False),
    "IC(paraclinoid)": ("internal carotid artery, paraclinoid segment", False),
    "IC(C1)": ("internal carotid artery, terminal segment", None),
    "IC top": ("internal carotid artery terminus", True),
    "IC tip": ("internal carotid artery terminus", True),
    "IC-AchA": ("internal carotid artery, anterior choroidal segment", False),
    "IC-Ach": ("internal carotid artery, anterior choroidal segment", False),
    "IC-Oph": ("internal carotid artery, ophthalmic segment", False),
    "IC Cavernous": ("internal carotid artery, cavernous segment", False),
    "Acom": ("anterior communicating artery", True),
    "A1": ("anterior cerebral artery, A1 segment", None),
    "ACA distal": ("distal anterior cerebral artery", None),
    "BA tip": ("basilar tip", True),
    "BA": ("basilar artery trunk", None),
    "M1/M2": ("middle cerebral artery bifurcation", True),
    "M1": ("middle cerebral artery, M1 segment", None),
    "MCA distal": ("distal middle cerebral artery", None),
    "VA": ("vertebral artery", None),
    "P1": ("posterior cerebral artery, P1 segment", None),
    "PCA distal": ("distal posterior cerebral artery", None),
    "VA-PICA": ("vertebral artery, posterior inferior cerebellar artery origin", False),
    "BA-SCA": ("basilar artery, superior cerebellar artery origin", False),
}
POSTERIOR = {"BA", "VA", "PCA", "SCA", "PICA", "AICA"}
UMEDA_LOC = {"ICA without": ("internal carotid artery", None), "Acom": ("anterior communicating artery", True),
             "ICPC": ("internal carotid artery, posterior communicating segment", False),
             "BAB": ("basilar tip", True), "ICB": ("internal carotid artery terminus", True),
             "MCA": ("middle cerebral artery bifurcation", True), "BA": ("basilar artery", None),
             "VA": ("vertebral artery", False)}


def _yes(v) -> bool | None:
    s = str(v).strip().lower()
    return True if s in ("yes", "y", "1") else False if s in ("no", "n", "0") else None


def _rr(v) -> int | None:
    """Raymond-Roy class 1/2/3 from '1', '2', '3a', '3b', 1.0 ... ; None when missing."""
    m = re.match(r"\s*([123])", str(v)) if v is not None else None
    return int(m.group(1)) if m else None


def _labels(rr: int) -> dict[str, int]:
    return {"complete": int(rr == 1), "adequate": int(rr <= 2)}


def _example(source: str, idx, a: dict, study: dict, outcomes: list[tuple[str, str, float, int, str | None]]):
    qs, obs = {}, {}
    for outcome, modality, months, y, device in outcomes:
        k = question_key(outcome, modality, months)
        qs[k] = occlusion_question(outcome, modality, months, device)
        obs[k] = {"y": int(y), "n": 1, "w": 1.0}
    st = {k: v for k, v in study.items() if k != "pmid"}
    return {"id": f"{source}|{idx}", "pmid": study["pmid"], "source": source, "aneurysm": a, "study": st,
            "request": {"state": full_state(a, st), "questions": qs}, "obs": obs}


def post_procedure(ex: dict) -> dict | None:
    """The same patient in post-procedure mode: its end-of-procedure Raymond-Roy class becomes an input and only
    its follow-up questions are asked. None when the patient has no end-of-procedure class or no follow-up."""
    obs = ex["obs"]
    imm = {}
    for k, o in obs.items():
        outcome, mod, months = k.split("|")
        if float(months) == 0:
            imm.setdefault(mod, {})[outcome] = o["y"]
    fu = [k for k in obs if float(k.split("|")[2]) > 0]
    if not fu:
        return None
    mod = fu[0].split("|")[1]
    g = imm.get(mod, {})
    if g.get("complete") == 1:
        cls = 1
    elif g.get("complete") == 0 and "adequate" in g:
        cls = 2 if g["adequate"] == 1 else 3
    else:
        return None
    a = {**ex["aneurysm"], "immediate_class": cls}
    qs = {k: ex["request"]["questions"][k] for k in fu}
    return {"id": f"{ex['id']}|post", "pmid": ex["pmid"], "source": ex["source"], "aneurysm": a, "study": ex["study"],
            "request": {"state": full_state(a, ex["study"]), "questions": qs}, "obs": {k: obs[k] for k in fu}}


def _sex(v) -> str | None:
    s = str(v).strip().upper()
    return "female" if s.startswith("F") else "male" if s.startswith("M") else None


def _age(v):
    x = _num(v)
    return x if x is not None and 10 < x < 100 else None


def _base(size, neck, age, sex) -> dict[str, Any]:
    a: dict[str, Any] = {}
    s, n = _num(size), _num(neck)
    if s is not None and 0.5 < s < 60:
        a["size_mm"] = round(s, 1)
    if n is not None and 0.3 < n < 30:
        a["neck_mm"] = round(n, 1)
    if age is not None:
        a["age"] = age
    if sex:
        a["sex"] = sex
    return a


def nambu(rows: list) -> list[dict]:
    hdr = [str(h).strip() if h is not None else "" for h in rows[0]]
    c = {h: i for i, h in enumerate(hdr)}
    out = []
    for r in rows[1:]:
        if r[c["No"]] is None:
            continue
        rr = _rr(r[c["MRRC"]])
        if rr is None:
            continue
        a = _base(r[c["Max size"]], r[c["Neck width"]], _age(r[c["Age"]]), _sex(r[c["Sex"]]))
        if "size_mm" not in a:
            continue
        l1, l2 = str(r[c["Location 1"]] or "").strip(), str(r[c["Location 2"]] or "").strip()
        text, bif = NAMBU_LOC.get(l1, (l1 or l2 or None, None))
        if text:
            a["location"] = text
        if l2:
            a["circulation"] = "posterior" if l2.upper() in POSTERIOR else "anterior"
        if bif is not None:
            a["bifurcation"] = bif
        rup = _yes(r[c["Ruptured"]])
        if rup is not None:
            a["ruptured"] = rup
        mod = "SAC" if _yes(r[c["Stent-assisted"]]) else "BAC" if _yes(r[c["Baloon-assisted"]]) else "coil"
        lab = _labels(rr)
        out.append(_example("nambu", r[c["No"]], a, STUDY["nambu"],
                            [(o, mod, 0.0, lab[o], None) for o in ("complete", "adequate")]))
    return out


def nambu_retreatment(rows: list, months: float = 12.0) -> list[dict]:
    """Nambu patients in post-procedure mode for the retreatment endpoint (Ogilvy's endpoint).

    State: the patient's aneurysm, end-of-procedure class (MRRC 3a/3b -> 3) and coil packing density (VER).
    Questions: complete and adequate occlusion at `months`; both carry y = 1 - retreatment, so a higher predicted
    occlusion probability should mean a lower retreatment risk. `raw` keeps MRRC, VER, stent and retreatment for the
    published scores."""
    hdr = [str(h).strip() if h is not None else "" for h in rows[0]]
    c = {h: i for i, h in enumerate(hdr)}
    by_no = {r[c["No"]]: r for r in rows[1:] if r[c["No"]] is not None}
    out = []
    for ex in nambu(rows):
        r = by_no[int(ex["id"].split("|")[1])] if ex["id"].split("|")[1].isdigit() else by_no[ex["id"].split("|")[1]]
        retreat = _yes(r[c["Re-treatment"]])
        if retreat is None:
            continue
        rr = _rr(r[c["MRRC"]])
        a = {**ex["aneurysm"], "immediate_class": rr}
        ver = _num(r[c["VER"]])
        if ver is not None and 3 <= ver <= 80:
            a["packing_density_pct"] = round(ver, 1)
        mod = next(iter(ex["obs"])).split("|")[1]
        qs, obs = {}, {}
        for o in ("complete", "adequate"):
            k = question_key(o, mod, months)
            qs[k] = occlusion_question(o, mod, months, None)
            obs[k] = {"y": int(not retreat), "n": 1, "w": 1.0}
        out.append({"id": f"{ex['id']}|retx", "pmid": ex["pmid"], "source": "nambu", "aneurysm": a,
                    "study": ex["study"], "request": {"state": full_state(a, ex["study"]), "questions": qs},
                    "obs": obs, "raw": {"MRRC": str(r[c["MRRC"]]).strip(), "VER": ver,
                                        "stent": _yes(r[c["Stent-assisted"]]), "retreatment": retreat,
                                        "recurrence_type": r[c["Recurrence type"]]}})
    return out


UMEDA_GRADE = {"CO": 1, "NR": 2, "BF": 3}


def _umeda_grade(v) -> int | None:
    s = str(v or "").strip().upper()
    for k, g in UMEDA_GRADE.items():
        if s.startswith(k):
            return g
    return None


def umeda(rows: list) -> list[dict]:
    hdr = [str(h).strip() if h is not None else "" for h in rows[0]]
    col = lambda name: hdr.index(name)  # noqa: E731  first occurrence
    out = []
    for i, r in enumerate(rows[1:], 1):
        if r[0] is None:
            continue
        a = _base(r[col("Maximum Size")], r[col("Neck Width")], _age(r[col("age")]), _sex(r[col("sex")]))
        if "size_mm" not in a:
            continue
        a["ruptured"] = False
        text, bif = UMEDA_LOC.get(str(r[col("AN Location")] or "").strip(), (None, None))
        if text:
            a["location"] = text
            a["circulation"] = "posterior" if text.startswith(("basilar", "vertebral")) else "anterior"
        if bif is not None:
            a["bifurcation"] = bif
        vers = [v for v in (_num(r[col(c)]) for c in ("Bare VER", "Hydro VER") if c in hdr) if v is not None and 3 <= v <= 80]
        if vers:  # volume embolization ratio of the coils used (percent); procedural, post-procedure mode only
            a["packing_density_pct"] = round(max(vers), 1)
        outs = []
        g0 = _umeda_grade(r[col("CAG immediate")])
        if g0:
            outs += [(o, "coil", 0.0, _labels(g0)[o], None) for o in ("complete", "adequate")]
        g1, m1 = _umeda_grade(r[col("DSA_result")]), _num(r[col("Angio f/u")])
        if g1 and m1 and 0 < m1 <= 120:
            outs += [(o, "coil", float(m1), _labels(g1)[o], None) for o in ("complete", "adequate")]
        if outs:
            out.append(_example("umeda", i, a, STUDY["umeda"], outs))
    return out


def celik(rows: list) -> list[dict]:
    hdr = [str(h).strip() if h is not None else "" for h in rows[0]]
    find = lambda pat: next(i for i, h in enumerate(hdr) if re.search(pat, h, re.I))  # noqa: E731
    c = {"id": find(r"^Patient ID"), "sex": find(r"^Sex"), "age": find(r"^Age"), "size": find(r"^Aneurysm size"),
         "neck": find(r"^Neck width"), "method": find(r"^Method"), "rr0": find(r"^Immediate RROC"),
         "m1": find(r"^Mid-term FU interval"), "rr1": find(r"^Mid-term RROC"),
         "m2": find(r"^Long-term FU interval"), "rr2": find(r"^Long-term RROC")}
    out = []
    for r in rows[1:]:
        if r[c["id"]] is None:
            continue
        a = _base(r[c["size"]], r[c["neck"]], _age(r[c["age"]]), _sex(r[c["sex"]]))
        if "size_mm" not in a:
            continue
        a.update(ruptured=False, location="basilar tip", circulation="posterior", bifurcation=True)
        meth = str(r[c["method"]] or "").strip()
        if meth.upper().startswith("WEB"):
            mod, dev = "WEB", meth
        elif "stent" in meth.lower():
            mod, dev = "SAC", None
        elif meth.lower().startswith("coil"):
            mod, dev = "coil", None
        else:
            continue
        outs = []
        for rk, mk in (("rr0", None), ("rr1", "m1"), ("rr2", "m2")):
            g = _rr(r[c[rk]])
            months = 0.0 if mk is None else _num(r[c[mk]])
            if g is None or months is None or not 0 <= months <= 120 or (mk and months <= 0):
                continue
            outs += [(o, mod, float(months), _labels(g)[o], dev) for o in ("complete", "adequate")]
        # two follow-ups can land on the same month; keep the later column's grade
        if outs:
            out.append(_example("celik", r[c["id"]], a, STUDY["celik"], outs))
    return out


# FRED Jr (Kocer 2021) location codes -> (text, circulation, bifurcation or None)
FREDJR_LOC = {
    "MCA bifur": ("middle cerebral artery bifurcation", "anterior", True),
    "MCA M1": ("middle cerebral artery, M1 segment", "anterior", False),
    "MCA M2": ("middle cerebral artery, M2 segment", "anterior", False),
    "MCA M3": ("middle cerebral artery, M3 segment", "anterior", False),
    "ACA A1": ("anterior cerebral artery, A1 segment", "anterior", False),
    "ACA A1/A2": ("anterior cerebral artery, A1/A2 junction", "anterior", None),
    "ACA A2": ("anterior cerebral artery, A2 segment", "anterior", False),
    "ACA A2/A3": ("anterior cerebral artery, A2/A3 junction", "anterior", None),
    "ACA A3": ("anterior cerebral artery, A3 segment", "anterior", False),
    "AcomA": ("anterior communicating artery", "anterior", True),
    "Acom": ("anterior communicating artery", "anterior", True),
    "PcomA": ("posterior communicating artery", "anterior", False),
    "ICA tip": ("internal carotid artery terminus", "anterior", True),
    "PCA P1": ("posterior cerebral artery, P1 segment", "posterior", False),
    "PCA P1/P2": ("posterior cerebral artery, P1/P2 junction", "posterior", None),
    "PCA P2": ("posterior cerebral artery, P2 segment", "posterior", False),
    "PCA P2/P3": ("posterior cerebral artery, P2/P3 junction", "posterior", None),
    "PCA P3": ("posterior cerebral artery, P3 segment", "posterior", False),
    "PCA SUCA": ("posterior cerebral artery", "posterior", None),
    "SCA": ("superior cerebellar artery", "posterior", None),
    "VA V4": ("vertebral artery, V4 segment", "posterior", False),
}
FREDJR_TYPE = {"S": ("saccular", None), "G": ("saccular", "giant aneurysm"), "F": ("fusiform", None),
               "D": (None, "dissecting aneurysm"), "B": (None, "blister-like aneurysm")}
FREDJR_MONTHS = (6.0, 12.0, 24.0, 36.0)


def _docx_tables(path: Path) -> list[list[list[str]]]:
    import zipfile
    from xml.etree import ElementTree as ET
    w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    root = ET.fromstring(zipfile.ZipFile(path).read("word/document.xml"))
    return [[["".join(n.text or "" for n in c.iter(w + "t")).strip() for c in r.findall(w + "tc")]
             for r in t.findall(w + "tr")] for t in root.iter(w + "tbl")]


def fredjr(t1: list, t2: list, t3: list) -> list[dict]:
    """Online Tables 1-3: anatomy, presentation, and OKM grade at 6/12/24/36 months per aneurysm. OKM D is complete
    occlusion; C (entry remnant) or D is adequate. Carried-forward ("c.f.") and missing values are not outcomes."""
    pres = {r[0]: r[2] for r in t2[1:]}
    okm = {r[0]: r[3] for r in t3[1:]}
    out = []
    for r in t1[1:]:
        aid, loc, typ, size, neck, coil = r[0], r[2], r[3], r[4], r[5], r[8]
        a = _base(_num_text(size), _num_text(neck), None, None)
        if "size_mm" not in a:
            continue
        if loc in FREDJR_LOC:
            a["location"], a["circulation"], bif = FREDJR_LOC[loc]
            if bif is not None:
                a["bifurcation"] = bif
        shape, note = FREDJR_TYPE.get(typ, (None, None))
        if shape:
            a["shape"] = shape
        if note:
            a["notes"] = [note]
        p = pres.get(aid, "").lower()
        if re.search(r"regrowth|remnant|after (previous )?(coil|clip|silk|stent)|failed clipping", p):
            a["prior_treatment"] = True
        if "sah" not in p or "another aneurysm" in p:
            a["ruptured"] = False
        mod = "FD_coil" if coil[:1].upper() == "Y" else "FD"
        outs = []
        for months, g in zip(FREDJR_MONTHS, okm.get(aid, "").split("/"), strict=False):
            g = g.strip()
            if not re.fullmatch(r"[ABCD][123]?", g):
                continue
            outs += [("complete", mod, months, int(g[0] == "D"), "FRED Jr"),
                     ("adequate", mod, months, int(g[0] in "CD"), "FRED Jr")]
        if outs:
            out.append(_example("fredjr", aid, a, STUDY["fredjr"], outs))
    return out


def _num_text(v):
    try:
        return float(str(v).strip())
    except ValueError:
        return None


def sheet_rows(directory: Path, name: str) -> list:
    import openpyxl
    wb = openpyxl.load_workbook(Path(directory) / FILES[name], read_only=True, data_only=True)
    return [r for r in wb[wb.sheetnames[0]].iter_rows(values_only=True) if any(v is not None for v in r)]


def load(directory: Path) -> dict[str, list[dict]]:
    import openpyxl

    def rows(name, sheet=None):
        wb = openpyxl.load_workbook(Path(directory) / FILES[name], read_only=True, data_only=True)
        ws = wb[sheet] if sheet else wb[wb.sheetnames[0]]
        return [r for r in ws.iter_rows(values_only=True) if any(v is not None for v in r)]

    out = {"nambu": nambu(rows("nambu")), "umeda": umeda(rows("umeda")), "celik": celik(rows("celik"))}
    fj = Path(directory) / FILES["fredjr"]
    if fj.exists():
        out["fredjr"] = fredjr(*_docx_tables(fj)[:3])
    return out
