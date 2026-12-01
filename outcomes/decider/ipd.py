"""External patient-level test cohort: open Pipeline/Surpass database (Mendeley Data 10.17632/nzzx92ky6r.2, CC BY 4.0).

Each patient becomes a decider request with the same state format as training. Device is taken from the patient
index prefix (PL = Pipeline, SS = Surpass Streamline), which agrees with the workbook's Device column (PL=1, SS=0)
for every patient. The segment codebook is stored in the workbook itself (a note cell in the Demographics sheet:
ophthalmic ICA 1, communicating ICA 2, cavernous ICA 3, choroidal ICA 4, vertebral 5, vertebrobasilar junction 6,
pericallosal 7, posterior cerebral 8). Smoking, hypertension and fusiform morphology (dome-to-neck column) are
patient-level fields of the same sheet.
"""
from __future__ import annotations

from ..fit import _columns, _num
from .state import request

DEMO = {"index": None, "device": "Device", "age": "Age", "sex": "Gender (M=1F=2)", "rupture": "Rupture",
        "dome": "Dome Height", "neck": "Neck Width", "size": "Largest Dimension"}
OPTIONAL = {"segment": "Segment", "smoker": "Smoker", "htn": "HTN", "ratio": "DH:NW ratio"}
SEGMENTS = {1: ("internal carotid artery, ophthalmic segment", "anterior", False),
            2: ("internal carotid artery, communicating segment", "anterior", False),
            3: ("internal carotid artery, cavernous segment", "anterior", False),
            4: ("internal carotid artery, choroidal segment", "anterior", False),
            5: ("vertebral artery", "posterior", None), 6: ("vertebrobasilar junction", "posterior", None),
            7: ("pericallosal artery", "anterior", None), 8: ("posterior cerebral artery", "posterior", None)}
FU = {"months": "Months to FU 1", "occluded": "FU1 100% occluded?"}
DEVICES = {"PL": "Pipeline Embolization Device", "SS": "Surpass Streamline"}


def patients(demo_rows: list, fu_rows: list, with_demographics: bool = True,
             study: dict | None = None) -> tuple[list[dict], dict]:
    wanted = {k: v for k, v in DEMO.items() if v is not None}
    dc, fc = _columns(demo_rows[0], wanted), _columns(fu_rows[0], FU)
    hdr = [str(h).strip() if h is not None else "" for h in demo_rows[0]]
    dc.update({k: hdr.index(v) for k, v in OPTIONAL.items() if v in hdr})

    def opt(row, key):
        return row[dc[key]] if key in dc and dc[key] < len(row) else None
    fu = {r[0]: r for r in fu_rows[1:] if r and r[0] is not None}
    out, excluded = [], {}

    def drop(reason):
        excluded[reason] = excluded.get(reason, 0) + 1

    for d in demo_rows[1:]:
        if not d or d[0] is None:
            continue
        pid = str(d[0])
        prefix = pid[:2]
        if prefix not in DEVICES:
            drop("unknown_device_prefix")
            continue
        code = d[dc["device"]]
        if code is not None and code != (1 if prefix == "PL" else 0):
            drop("device_code_disagrees_with_index")
            continue
        f = fu.get(d[0])
        months = _num(f[fc["months"]]) if f else None
        occ = f[fc["occluded"]] if f else None
        if months is None or occ not in (0, 1) or not 0 <= months <= 120:
            drop("no_first_followup")
            continue
        size = _num(d[dc["size"]])
        if size is None or not 0.5 < size < 60:
            drop("size_missing")
            continue
        a = {"size_mm": round(size, 1)}
        seg = SEGMENTS.get(opt(d, "segment"))
        if seg:
            a["location"], a["circulation"] = seg[0], seg[1]
            if seg[2] is not None:
                a["bifurcation"] = seg[2]
        if str(opt(d, "ratio")).strip().lower() == "fusiform":
            a["shape"] = "fusiform"
        dome, neck = _num(d[dc["dome"]]), _num(d[dc["neck"]])
        if dome and dome > 0:
            a["dome_mm"] = round(dome, 1)
        if neck and neck > 0:
            a["neck_mm"] = round(neck, 1)
        if d[dc["rupture"]] in (0, 1):
            a["ruptured"] = bool(d[dc["rupture"]])
        if with_demographics:
            age = _num(d[dc["age"]])
            if age and 10 < age < 100:
                a["age"] = age
            sex = d[dc["sex"]]
            if sex in (1, 2):
                a["sex"] = "male" if sex == 1 else "female"
            for key, col in (("smoker", "smoker"), ("hypertension", "htn")):
                if opt(d, col) in (0, 1):
                    a[key] = bool(opt(d, col))
        dev = DEVICES[prefix]
        hdr_fu = [str(h).strip() if h is not None else "" for h in fu_rows[0]]
        later = []
        if "Months to FU 2" in hdr_fu and "FU2 100% occluded?" in hdr_fu:
            m2, o2 = _num(f[hdr_fu.index("Months to FU 2")]), f[hdr_fu.index("FU2 100% occluded?")]
            if m2 is not None and o2 in (0, 1) and months < m2 <= 120:
                later.append((float(m2), int(o2)))
        out.append({"id": pid, "aneurysm": a, "device": dev, "months": float(months), "occluded": int(occ),
                    "later": later,
                    "request": request(a, [("complete", "FD", float(months), dev)], study)})
    return out, excluded


def load(path, with_demographics: bool = True, study: dict | None = None) -> tuple[list[dict], dict]:
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    return patients(list(wb["Demographics"].iter_rows(values_only=True)), list(wb["FU"].iter_rows(values_only=True)),
                    with_demographics, study)
