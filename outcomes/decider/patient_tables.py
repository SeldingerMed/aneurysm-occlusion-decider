"""Per-patient outcome tables from open-access full texts (local Qwen endpoint), with deterministic verification.

    python -m outcomes.decider.patient_tables extract [--workers 4] [--limit N]
    python -m outcomes.decider.patient_tables verify

`extract` asks the model, once per paper, for every patient row the article reports individually (case tables,
case series in text) with the aneurysm, the treatment and an angiographic occlusion grade. Replies are cached in
extractions/patients/<pmid>.json.

`verify` admits a patient only when every number it uses (size, neck, dome, age, follow-up months) and its grade
text appear in the article text, the treatment maps to a known modality and the grade maps to complete/adequate on a
named scale. Admitted patients are written to datasets/patient_rows.json with their PMID, so each paper's patients
stay in that paper's split.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import re
import time
from pathlib import Path

from ..extract import _call, parse_json
from ..storage import subdir

SYSTEM = """You read neurointerventional articles and extract INDIVIDUAL PATIENT rows: patients or aneurysms that the
article reports one by one (a per-case table, a case list, or individually described cases), each with an
angiographic occlusion result. Never turn group statistics into patients. If the article has no individually
reported aneurysm with an occlusion grade, return {"patients": []}.

Return JSON only:
{"patients": [{
  "case": "case label as written",
  "age": number|null, "sex": "F"|"M"|null,
  "location": "artery/segment as written"|null,
  "size_mm": number|null, "neck_mm": number|null, "dome_mm": number|null,
  "ruptured": true|false|null,
  "shape": "saccular"|"fusiform"|"dissecting"|"blister"|null,
  "treatment": one of "coil","BAC","SAC","FD","FD_coil","WEB","intrasaccular_other","clip","other",
  "device": "device name as written"|null,
  "outcomes": [{"months": number (0 = end of procedure), "scale": "RR"|"OKM"|"WOS"|"text",
                "grade": "grade exactly as written", "complete": true|false, "adequate": true|false}],
  "evidence": "the exact table row or sentence this patient comes from (verbatim, <= 300 chars)"
}]}

Evidence must be copied character for character from the article: for a table patient, the patient's whole table
line exactly as it appears (cells separated by ' | ', no added labels such as 'Case' or 'Table 4'); when the
patient's data are split across several tables, copy each of those lines verbatim, separated by ' ; '.
Rules: numbers exactly as written in the article; null when not stated. complete = Raymond-Roy 1 / OKM D / WOS A /
"complete occlusion". adequate = complete or neck remnant (RR 1-2, OKM C3-D, WOS A-C). Follow-up months: convert
weeks/years to months only when the article gives them. One outcome per reported timepoint."""

MODALITIES = {"coil", "BAC", "SAC", "FD", "FD_coil", "WEB", "intrasaccular_other", "clip"}
OCCLUSION_WORDS = re.compile(r"(?i)occlu|obliterat|remnant|residu|filling|recanal|recurr|\b(CO|NR|RN|BF|RA|CR|IR)\b")
# Device names that fix the treatment class whatever the model wrote.
FD_DEVICE = re.compile(r"(?i)pipeline|\bped\b|surpass|\bfred\b|\bsilk\b|\bp64\b|\bp48\b|tubridge|derivo")
STENT_DEVICE = re.compile(r"(?i)\blvis\b|neuroform|enterprise|\batlas\b|solitaire|\bleo\b|acclino|credo|pulserider")
WEB_DEVICE = re.compile(r"(?i)\bweb\b|woven endobridge|contour|\bluna\b|artisse|medina")
# Shapes outside the model's population (saccular aneurysms): no neck, different treatment logic.
EXCLUDED_SHAPES = {"dissecting", "blister"}
ROMAN = {"i": 1, "ii": 2, "iii": 3}
RR_GRADE = re.compile(r"^(?:class|grade|mrrc|rroc|roc|rrs|rr|rs|og)?\s*(iii|ii|i|[123])\s*[abc]?$")
OKM_GRADE = re.compile(r"^(?:okm)?\s*([abcd])\s*[0-3]?$")


def grade_labels(scale: str, grade) -> tuple[bool, bool] | None:
    """(complete, adequate) read from a Raymond-Roy or O'Kelly-Marotta grade; None when the grade is not a class.

    Raymond-Roy 1 complete, 2 neck remnant (adequate), 3 / 3a / 3b aneurysm remnant. OKM D complete, C (any
    sub-grade) neck remnant, A and B aneurysm filling. Other scales and free text keep the reader's labels.
    """
    g = re.sub(r"[\s.\-]+", " ", str(grade or "")).strip().lower()
    if scale == "RR":
        m = RR_GRADE.match(g)
        if m:
            k = m.group(1)
            c = ROMAN.get(k) or int(k)
            return c == 1, c <= 2
    if scale == "OKM":
        m = OKM_GRADE.match(g)
        if m:
            k = m.group(1)
            return k == "d", k in "cd"
    return None


def reconcile_treatment(treatment: str, device) -> str | None:
    """Treatment class consistent with the named device; None when they contradict."""
    d = str(device or "")
    if FD_DEVICE.search(d):
        return treatment if treatment in ("FD", "FD_coil") else None
    if WEB_DEVICE.search(d):
        return treatment if treatment in ("WEB", "intrasaccular_other") else None
    if STENT_DEVICE.search(d):
        if treatment == "coil":
            return "SAC"  # coils with a named stent are stent-assisted, however the stent was used
        return treatment if treatment in ("SAC", "BAC") else None
    return treatment


def extract_one(pmid: str, text: str, outdir: Path, tries: int = 2) -> str:
    out = outdir / f"{pmid}.json"
    if out.exists():
        return "cached"
    user = f"PMID {pmid}. Article text:\n{text}\n\nReturn the JSON object."
    err = None
    for attempt in range(tries):
        try:
            t0 = time.time()
            resp = _call([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                         max_tokens=16000, effort="low", timeout=900)
            obj = parse_json(resp["choices"][0]["message"].get("content") or "")
            tmp = out.with_suffix(".tmp")
            tmp.write_text(json.dumps({"pmid": pmid, "seconds": round(time.time() - t0, 1), "model": resp.get("model"),
                                       "finish_reason": resp["choices"][0].get("finish_reason"), "reply": obj}))
            tmp.replace(out)
            return "ok"
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"[:300]
            time.sleep(3 * (attempt + 1))
    (outdir / f"{pmid}.failed").write_text(err or "unknown")
    return "failed"


# ------------------------------------------------------------------ verification
def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", t.replace("\u00b7", ".").replace(",", ".")).lower()


def number_in_text(x, text_n: str) -> bool:
    if x is None:
        return True
    try:
        v = float(x)
    except (TypeError, ValueError):
        return False
    forms = {f"{v:g}", f"{v:.1f}", f"{v:.2f}", str(int(v)) if v == int(v) else f"{v:g}"}
    return any(re.search(rf"(?<![\d.]){re.escape(f)}(?![\d])", text_n) for f in forms)


NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 8: "eight", 9: "nine", 10: "ten",
                12: "twelve", 18: "eighteen", 24: "twenty-four", 36: "thirty-six"}


def months_stated(m: float, ev: str, text_n: str, grades: tuple[str, ...] = ()) -> bool:
    """A follow-up time is stated for this patient: as a number in the patient's own row (ignoring cells that are
    just one of its grades, so 'RR 1' never reads as '1 month'), as days that convert to it, as a word ('six
    months') in the row, as whole years next to 'year', or as an explicit timepoint the paper names ('6-month',
    '6 months'), which is how per-timepoint table columns are labelled. A bare small number elsewhere in the paper
    is not enough."""
    cells = [c.strip() for c in re.split(r"\|", ev)]
    row = " | ".join(c for c in cells if c not in grades)
    if number_in_text(m, row):
        return True
    if "day" in text_n:  # 'D, 183': a grade with its follow-up in days in the same cell
        for c in cells:
            mm = re.match(r"^([a-z0-9]{1,4})\W+(\d{2,4})$", c)
            if mm and mm.group(1) in grades and abs(int(mm.group(2)) / 30.44 - m) <= max(0.5, 0.1 * m):
                return True
    if m % 12 == 0 and re.search(r"\b(year|yr)", ev) and number_in_text(m / 12, row):
        return True
    if m == int(m):
        w = NUMBER_WORDS.get(int(m))
        if w and re.search(rf"\b{w}[\s-]*month", ev):
            return True
        if re.search(rf"(?<![\d.]){int(m)}[\s-]*(month|mo\b)", text_n):
            return True
    return False


def months_in_row(m: float, ev: str) -> bool:
    """A follow-up time is stated in the patient's own row: as months, or as whole years next to 'year'/'yr'."""
    if number_in_text(m, ev):
        return True
    return m % 12 == 0 and bool(re.search(r"\b(year|yr)", ev)) and number_in_text(m / 12, ev)


def check_patient(p: dict, text_n: str, single: bool = False) -> tuple[bool, str]:
    """single: the paper reports exactly one patient (a case report), so the size may be stated in a different
    sentence from the quoted evidence; it must still appear in the article text."""
    if p.get("treatment") not in MODALITIES:
        return False, "treatment"
    t = reconcile_treatment(p["treatment"], p.get("device"))
    if t is None:
        return False, "device"
    p["treatment"] = t
    if p.get("shape") in EXCLUDED_SHAPES:
        return False, "shape"
    for k in ("size_mm", "neck_mm", "dome_mm", "age"):
        if not number_in_text(p.get(k), text_n):
            return False, f"number_{k}"
    if p.get("size_mm") is None or not 0.5 < float(p["size_mm"]) < 60:
        return False, "size"
    ev = _norm(str(p.get("evidence") or ""))
    parts = [re.sub(r"^(case|patient|pt\.?|no\.?)\s*(?=\d)", "", s.strip()) for s in re.split(r";|\n|\.\.\.|\u2026|\[\.\.\.\]", ev)]
    parts = [s for s in parts if len(s) >= 8]
    if not parts or not all(s[:80] in text_n for s in parts):
        return False, "evidence"
    # the patient's own row or sentence must carry its size (a number elsewhere in the paper is not enough)
    if not single and not number_in_text(p["size_mm"], ev):
        return False, "size_not_in_row"
    good = []
    grades = tuple(_norm(str(o.get("grade") or "")).strip() for o in p.get("outcomes") or [])
    for o in p.get("outcomes") or []:
        if o.get("scale") not in ("RR", "OKM", "WOS", "text"):
            continue
        if o["scale"] == "text" and not OCCLUSION_WORDS.search(str(o.get("grade") or "")):
            continue
        m = o.get("months")
        if not isinstance(m, (int, float)) or not 0 <= m <= 240:
            continue
        if m != 0 and not months_stated(m, ev, text_n, grades):
            continue
        if not isinstance(o.get("complete"), bool) or not isinstance(o.get("adequate"), bool):
            continue
        if o["complete"] and not o["adequate"]:
            continue
        if _norm(str(o.get("grade") or "")) not in ev:
            continue
        fixed = grade_labels(o["scale"], o.get("grade"))
        if fixed is not None:
            o = {**o, "complete": fixed[0], "adequate": fixed[1]}
        good.append(o)
    if not good:
        return False, "outcomes"
    p["outcomes"] = good
    if p.get("shape") == "fusiform":
        p["neck_mm"] = None  # a fusiform aneurysm has no neck; a number in that column is a diameter
    return True, "ok"


# ------------------------------------------------------------------ training examples
POSTERIOR_LOC = re.compile(r"(?i)basilar|vertebr|\b(ba|va|pica|aica|sca|pca|p[1-4]|vb|vbj)\b|cerebell|posterior cerebral")
BIFURCATION_LOC = re.compile(r"(?i)\b(ba|basilar)\s*(tip|top|apex|bif)|bifurc|\bm1\s*/\s*m2\b|\bmca\s*(bif|b)\b|"
                             r"\b(acom|acoa|acoma|acomm)\b|anterior communicating|terminus|\bica\s*(t|term|top)\b")
SIDEWALL_LOC = re.compile(r"(?i)\b(pcom|pcoa|pcomm|ic-pc)\b|posterior communicating|paraclinoid|ophthalm|cavernous|"
                          r"hypophys|choroid|\bsha\b|\boa\b")
JUNK_LOC = {"absent", "present", "yes", "no", "none", "-", "na", "n/a"}
OPEN_COHORT_PMIDS = {"36129919", "29284057", "35764798"}  # Nambu, Umeda, Celik: already used from their own files


def aneurysm_of(p: dict) -> dict:
    from .ipd_open import _base
    a = _base(p.get("size_mm"), p.get("neck_mm"), p.get("age") if p.get("age") and 10 < p["age"] < 100 else None,
              {"F": "female", "M": "male"}.get(str(p.get("sex") or "").upper()[:1]))
    d = p.get("dome_mm")
    if isinstance(d, (int, float)) and 0.3 < d < 60:
        a["dome_mm"] = round(float(d), 1)
    loc = str(p.get("location") or "").strip()
    if loc and loc.lower() not in JUNK_LOC:
        a["location"] = loc
        a["circulation"] = "posterior" if POSTERIOR_LOC.search(loc) else "anterior"
        if BIFURCATION_LOC.search(loc):
            a["bifurcation"] = True
        elif SIDEWALL_LOC.search(loc):
            a["bifurcation"] = False
    if isinstance(p.get("ruptured"), bool):
        a["ruptured"] = p["ruptured"]
    if p.get("shape") in ("saccular", "fusiform"):
        a["shape"] = p["shape"]
    for k in ("branch_involved", "prior_treatment", "smoker", "hypertension"):
        if isinstance(p.get(k), bool):
            a[k] = p[k]
    for k in ("packing_density_pct", "device_count"):  # procedural: used only in post-procedure mode
        if isinstance(p.get(k), (int, float)) and not isinstance(p.get(k), bool):
            a[k] = p[k]
    return a


def study_of(pmid: str, rows: list[dict], scale: str | None) -> dict:
    """Study context for a paper's patients: design, centres and year from its literature rows when it has any."""
    mine = [r for r in rows if r["pmid"] == pmid]
    s: dict = {"pmid": pmid, "design": "retrospective", "multicenter": False}
    if mine:
        s.update(design=mine[0].get("design") or "retrospective", multicenter=mine[0].get("multicenter"),
                 year=mine[0].get("year"))
    if scale in ("RR", "OKM", "WOS"):
        s["scale"] = scale
    return {k: v for k, v in s.items() if v is not None}


def examples(patients: list[dict], rows: list[dict]) -> list[dict]:
    """One example per verified patient, in the format of ipd_open; outcomes at the same timepoint keep the last."""
    from .ipd_open import _example
    out = []
    for p in patients:
        if p["pmid"] in OPEN_COHORT_PMIDS:
            continue
        a = aneurysm_of(p)
        if "size_mm" not in a:
            continue
        outs = []
        for o in p["outcomes"]:
            outs += [("complete", p["treatment"], float(o["months"]), int(o["complete"]), p.get("device")),
                     ("adequate", p["treatment"], float(o["months"]), int(o["adequate"]), p.get("device"))]
        scale = next((o["scale"] for o in p["outcomes"] if o["scale"] != "text"), None)
        out.append(_example("papers", f"{p['pmid']}:{p['idx']}", a, study_of(p["pmid"], rows, scale), outs))
    return out


def verify(ex_dir: Path, ft_dir: Path) -> dict:
    admitted, reasons, papers = [], {}, {}
    for f in sorted(ex_dir.glob("*.json")):
        if f.name.startswith("._"):
            continue
        rec = json.loads(f.read_text())
        pmid = rec["pmid"]
        text_n = _norm(json.loads((ft_dir / f"{pmid}.json").read_text())["text"])
        pats = (rec.get("reply") or {}).get("patients") or []
        ok = 0
        for i, p in enumerate(pats):
            q = dict(p)
            good, why = check_patient(q, text_n, single=len(pats) == 1)
            reasons[why] = reasons.get(why, 0) + 1
            if good:
                admitted.append({"pmid": pmid, "idx": i, **q})
                ok += 1
        if pats:
            papers[pmid] = {"reported": len(pats), "admitted": ok}
    return {"patients": admitted, "reasons": reasons, "papers": papers}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("extract", "verify", "enrich"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    ft_dir, ex_dir = subdir("fulltext"), subdir("extractions/patients")
    if a.cmd == "enrich":
        print(json.dumps(run_enrich(a.workers)))
        return
    if a.cmd == "extract":
        files = sorted(p for p in ft_dir.glob("*.json") if not p.name.startswith("._"))
        if a.limit:
            files = files[:a.limit]
        todo = [(json.loads(p.read_text())) for p in files]
        counts: dict = {}
        with cf.ThreadPoolExecutor(a.workers) as pool:
            futs = {pool.submit(extract_one, r["pmid"], r["text"], ex_dir): r["pmid"] for r in todo}
            for n, fu in enumerate(cf.as_completed(futs), 1):
                s = fu.result()
                counts[s] = counts.get(s, 0) + 1
                if n % 20 == 0:
                    print(json.dumps({"done": n, "of": len(todo), **counts}), flush=True)
        print(json.dumps({"done": len(todo), **counts}))
    else:
        res = verify(ex_dir, ft_dir)
        (subdir("datasets") / "patient_rows.json").write_text(json.dumps(res, indent=1))
        print(json.dumps({"admitted": len(res["patients"]), "papers": len(res["papers"]),
                          "reasons": res["reasons"]}, indent=1))



# ------------------------------------------------------------------ enrichment: extra case features
ENRICH_SYSTEM = """You are given a neurointerventional article and a list of individually reported patients already
extracted from it (case label and the verbatim row or sentence each came from). For EACH listed patient, report the
following only when the article states it for that patient (null otherwise; never infer from group statistics):

  "branch_involved": true|false   a branch artery arises from the aneurysm sac or neck (or the article says it does not)
  "prior_treatment": true|false   the aneurysm had been treated before (recurrence, retreatment, previously coiled/clipped)
  "smoker": true|false            current or former smoker
  "hypertension": true|false
  "packing_density_pct": number   coil packing density / volume embolization ratio in percent, as written
  "device_count": number          number of flow diverters / stents implanted in this procedure

Return JSON only: {"patients": [{"case": "<case label exactly as given>", "<field>": value, ...,
  "quotes": {"<field>": "verbatim text from the article (<= 200 chars) that states this value for this patient"}}]}
Every non-null field needs a quote. For table values, quote the patient's table row (the same row text as given)."""

ENRICH_FIELDS = ("branch_involved", "prior_treatment", "smoker", "hypertension", "packing_density_pct",
                 "device_count")


def enrich_one(pmid: str, text: str, cases: list[dict], outdir: Path, tries: int = 2) -> str:
    out = outdir / f"{pmid}.json"
    if out.exists():
        return "cached"
    listing = "\n".join(f"- case: {c['case']!r}; row: {c['evidence'][:300]!r}" for c in cases)
    user = f"PMID {pmid}. Patients:\n{listing}\n\nArticle text:\n{text}\n\nReturn the JSON object."
    err = None
    for attempt in range(tries):
        try:
            resp = _call([{"role": "system", "content": ENRICH_SYSTEM}, {"role": "user", "content": user}],
                         max_tokens=12000, effort="low", timeout=900)
            obj = parse_json(resp["choices"][0]["message"].get("content") or "")
            tmp = out.with_suffix(".tmp")
            tmp.write_text(json.dumps({"pmid": pmid, "reply": obj}))
            tmp.replace(out)
            return "ok"
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"[:300]
            time.sleep(3 * (attempt + 1))
    (outdir / f"{pmid}.failed").write_text(err or "unknown")
    return "failed"


def run_enrich(workers: int = 4) -> dict:
    ft_dir, en_dir = subdir("fulltext"), subdir("extractions/enrich")
    pats = json.loads((subdir("datasets") / "patient_rows.json").read_text())["patients"]
    by: dict[str, list[dict]] = {}
    for p in pats:
        by.setdefault(p["pmid"], []).append(p)
    counts: dict = {}
    with cf.ThreadPoolExecutor(workers) as pool:
        futs = {pool.submit(enrich_one, pmid, json.loads((ft_dir / f"{pmid}.json").read_text())["text"], cs, en_dir): pmid
                for pmid, cs in by.items()}
        for n, fu in enumerate(cf.as_completed(futs), 1):
            s = fu.result()
            counts[s] = counts.get(s, 0) + 1
            if n % 10 == 0:
                print(json.dumps({"done": n, "of": len(by), **counts}), flush=True)
    return {"papers": len(by), **counts}


FIELD_WORDS = {"branch_involved": r"branch|arising|arises|originat|incorporat|involv|ophthalmic artery|from the (sac|neck|dome)",
               "prior_treatment": r"previously (treated|coiled|clipped|embolized)|prior (treatment|coiling|clipping|embolization)"
                                  r"|recurrent aneurysm|were recurrent|was recurrent|retreatment of",
               "smoker": r"smok|cigar|tobacco", "hypertension": r"hypertens|\bhtn\b|blood pressure",
               "packing_density_pct": r"packing|\bver\b|embolization ratio|volume embol",
               "device_count": r"pipeline|\bped\b|surpass|fred|p64|silk|flow.?divert|stent|device|tubridge"}
COILED = ("coil", "SAC", "BAC", "FD_coil")
NEGATION = r"\b(no|not|without|none|denied|never|negative)\b"


def _fmt_num(v) -> str:
    return str(int(v)) if float(v).is_integer() else str(v)


def check_enrichment(case: dict, p: dict, text_n: str, single: bool = False) -> dict:
    """Fields from an enrichment reply that this patient's own text states unambiguously.

    The quote must be verbatim in the article and belong to the patient (its table row, a sentence naming it, or the
    only patient of a case report). An unlabeled table cell cannot show which column it sits in, so:
      true booleans need the field's own wording in the quote (a "Re-Tx." or "ophthalmic artery" cell qualifies);
      false booleans need a sentence (not a table row) with the field's wording and a negation;
      numbers need the field's wording next to them (packing density: also a cell with the value and the article
      defining packing density/VER; device count: a cell like "1 PED" or "2 x Pipeline").
    """
    ev = _norm(str(p.get("evidence") or ""))
    label = _norm(str(p.get("case") or ""))
    quotes = case.get("quotes") or {}
    out = {}
    for f in ENRICH_FIELDS:
        v = case.get(f)
        if v is None:
            continue
        q = _norm(str(quotes.get(f) or "")).strip()
        if len(q) < 4 or q[:80] not in text_n:
            continue
        if not (single or q[:40] in ev or ev[:40] in q or (len(label) >= 3 and label in q)):
            continue
        table = q.count("|") >= 2
        words = re.search(FIELD_WORDS[f], q) is not None
        if isinstance(v, bool):
            if f in ("packing_density_pct", "device_count"):
                continue
            if f == "prior_treatment" and table:  # a retreatment cell is usually the follow-up outcome
                continue
            if v and not words:
                continue
            if not v and (table or not words or not re.search(NEGATION, q)):
                continue
        elif isinstance(v, (int, float)):
            if f not in ("packing_density_pct", "device_count"):
                continue
            lo, hi = (3, 80) if f == "packing_density_pct" else (1, 10)
            if not lo <= v <= hi or not number_in_text(v, q):
                continue
            if f == "packing_density_pct" and p.get("treatment") not in COILED:
                continue
            n = re.escape(_fmt_num(v))
            if f == "device_count":
                if not re.search(rf"\b{n}\s*(x|×|\*)?\s*({FIELD_WORDS[f]})", q):
                    continue
            elif not words:
                cells = [c.strip().rstrip("%").strip() for c in q.split("|")]
                if not (table and _fmt_num(v) in cells and re.search(FIELD_WORDS[f], text_n)):
                    continue
        else:
            continue
        out[f] = v
    return out


def merge_enrichment(patients: list[dict]) -> tuple[list[dict], dict]:
    """Patients with verified enrichment fields added; counts of accepted values per field."""
    ft_dir, en_dir = subdir("fulltext"), subdir("extractions/enrich")
    counts: dict = {}
    texts: dict = {}
    replies: dict = {}
    npat: dict = {}
    for p in patients:
        npat[p["pmid"]] = npat.get(p["pmid"], 0) + 1
    out = []
    for p in patients:
        pmid = p["pmid"]
        if pmid not in replies:
            f = en_dir / f"{pmid}.json"
            replies[pmid] = {}
            if f.exists():
                for c in (json.loads(f.read_text()).get("reply") or {}).get("patients") or []:
                    replies[pmid].setdefault(str(c.get("case")), c)
                texts[pmid] = _norm(json.loads((ft_dir / f"{pmid}.json").read_text())["text"])
        c = replies[pmid].get(str(p.get("case")))
        q = dict(p)
        if c:
            got = check_enrichment(c, p, texts[pmid], single=npat[pmid] == 1)
            for k, v in got.items():
                counts[k] = counts.get(k, 0) + 1
            q.update(got)
        out.append(q)
    return out, counts


if __name__ == "__main__":
    main()
