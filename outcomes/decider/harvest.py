"""Patient-level case tables from the whole open-access endovascular aneurysm literature (Europe PMC).

    python -m outcomes.decider.harvest search        # candidate list -> harvest/candidates.jsonl
    python -m outcomes.decider.harvest tables        # full-text XML -> per-case tables -> harvest/fulltext/<pmid>.json
    python -m outcomes.decider.harvest extract       # local model: patient rows (patient_tables.extract_one)
    python -m outcomes.decider.harvest verify        # deterministic verification -> datasets/patient_rows_harvest.json

The original corpus (PubMed query, BioC text capped at 45k chars in document order) reached 391 full texts and could
cut tables at the end of long papers. This pass searches Europe PMC's open-access subset directly (title/abstract:
aneurysm + an endovascular term + an intracranial term), reads the JATS XML, and keeps only tables that look like
case tables (an occlusion term and at least three body rows). The extraction source text puts those tables first,
followed by the abstract and the methods/results sentences that state follow-up timing or grading scales, so the
same extraction prompt and the same verification (every number and grade in the patient's own table row) apply.
Only text and table cells are stored; full XML is not kept.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from ..storage import subdir

EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/"
QUERY = (
    '(TITLE_ABS:aneurysm OR TITLE_ABS:aneurysms) AND (TITLE_ABS:coil* OR TITLE_ABS:"flow diverter" OR '
    'TITLE_ABS:"flow diversion" OR TITLE_ABS:"flow-diverter" OR TITLE_ABS:pipeline OR TITLE_ABS:"WEB" OR '
    'TITLE_ABS:"Woven EndoBridge" OR TITLE_ABS:stent* OR TITLE_ABS:embolization OR TITLE_ABS:endovascular OR '
    'TITLE_ABS:intrasaccular) AND (TITLE_ABS:intracranial OR TITLE_ABS:cerebral OR TITLE_ABS:brain OR '
    'TITLE_ABS:basilar OR TITLE_ABS:carotid OR TITLE_ABS:communicating OR TITLE_ABS:vertebral OR '
    'TITLE_ABS:"middle cerebral") AND OPEN_ACCESS:y'
)
OCC = re.compile(r"(?i)raymond|\brr(oc|c|s)?\b|o.?kelly|\bokm\b|\bwos\b|occlu|recanal|recurr|remnant|residu|"
                 r"retreat|obliterat|neck rem|filling|\bmrrc\b")
TIMING = re.compile(r"(?i)follow[- ]?up|months?|year|raymond|o.?kelly|grading|scale|classif")
MAX_CHARS = 60000
_lock = threading.Lock()
_last = [0.0]


def _get(url: str, tries: int = 4, timeout: int = 90) -> bytes | None:
    for t in range(tries):
        with _lock:
            d = _last[0] + 0.4 - time.monotonic()
            if d > 0:
                time.sleep(d)
            _last[0] = time.monotonic()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "seldinger-outcomes/1.0 (research text mining)"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (404, 400):
                return None
            time.sleep(2 * (t + 1))
        except Exception:
            time.sleep(2 * (t + 1))
    return None


def search(query: str = QUERY) -> list[dict]:
    out, cursor = [], "*"
    while True:
        u = EPMC + "search?" + urllib.parse.urlencode({"query": query, "format": "json", "pageSize": 1000,
                                                       "cursorMark": cursor, "resultType": "lite"})
        raw = _get(u, timeout=180)
        if raw is None:
            raise SystemExit("Europe PMC search failed")
        d = json.loads(raw)
        for r in d.get("resultList", {}).get("result", []):
            if r.get("pmcid"):
                out.append({"pmcid": r["pmcid"], "pmid": r.get("pmid"), "title": r.get("title"),
                            "year": r.get("pubYear"), "journal": r.get("journalTitle"),
                            "suppl": r.get("hasSuppl") == "Y"})
        nxt = d.get("nextCursorMark")
        if not nxt or nxt == cursor or not d.get("resultList", {}).get("result"):
            break
        cursor = nxt
    return out


# ------------------------------------------------------------------ JATS tables

def _txt(el) -> str:
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip() if el is not None else ""


def table_rows(tw) -> tuple[str, list[list[str]]]:
    cap = " ".join(x for x in (_txt(tw.find("label")), _txt(tw.find("caption"))) if x)
    rows = []
    for tr in tw.iter("tr"):
        cells = []
        for c in tr:
            if c.tag in ("td", "th"):
                v = _txt(c)
                cells.extend([v] * max(1, min(int(c.get("colspan", "1") or 1), 8)))
        if any(cells):
            rows.append(cells)
    foot = _txt(tw.find("table-wrap-foot"))
    return (cap + (" Footnote: " + foot if foot else "")).strip(), rows


def is_case_table(cap: str, rows: list[list[str]]) -> bool:
    if len(rows) < 4:
        return False
    blob = cap + " " + " ".join(" ".join(r) for r in rows[:3])
    if not OCC.search(blob):
        return False
    # case tables have mostly short cells and a row per patient (not 'n (%)' summaries)
    body = rows[1:]
    pct = sum(bool(re.search(r"\d+\s*\(\s*\d+(\.\d+)?\s*%?\)", " ".join(r))) for r in body)
    return pct <= len(body) // 2


def source_text(xml: bytes) -> tuple[str, int]:
    root = ET.fromstring(xml)
    tables = []
    for tw in root.iter("table-wrap"):
        cap, rows = table_rows(tw)
        if is_case_table(cap, rows):
            tables.append("[TABLE] " + cap + "\n" + "\n".join(" | ".join(r) for r in rows))
    if not tables:
        return "", 0
    title = _txt(root.find(".//article-title"))
    abstract = _txt(root.find(".//abstract"))
    sents = []
    for sec in root.iter("sec"):
        head = _txt(sec.find("title")).lower()
        if re.search(r"method|material|result|follow|outcome|angiograph", head):
            for p in sec.findall("p"):
                for s in re.split(r"(?<=[.;])\s+", _txt(p)):
                    if TIMING.search(s) and len(s) < 600:
                        sents.append(s)
    text = "[TITLE] " + title + "\n" + "\n\n".join(tables) + "\n[ABSTRACT] " + abstract + "\n[METHODS/RESULTS] " + \
        " ".join(dict.fromkeys(sents))
    return text[:MAX_CHARS], len(tables)


def tables_batch(batch: list[dict], outdir, done_log) -> dict:
    """NCBI efetch (db=pmc) returns JATS for up to ~100 OA articles per request."""
    ids = ",".join(c["pmcid"].removeprefix("PMC") for c in batch)
    raw = _get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&retmode=xml&id=" + ids,
               timeout=240)
    by_id = {c["pmcid"].removeprefix("PMC"): c for c in batch}
    status = {c["pmcid"]: "no_xml" for c in batch}
    if raw:
        try:
            root = ET.fromstring(raw)
        except ET.ParseError:
            root = None
        for art in (root.iter("article") if root is not None else []):
            pmc = next((_txt(i) for i in art.iter("article-id") if i.get("pub-id-type") in ("pmc", "pmcid")), "")
            c = by_id.get(pmc.removeprefix("PMC"))
            if c is None:
                continue
            text, n = source_text(ET.tostring(art))
            status[c["pmcid"]] = "no_case_table"
            if n and c.get("pmid"):
                (outdir / f"{c['pmid']}.json").write_text(json.dumps(
                    {"pmid": c["pmid"], "pmcid": c["pmcid"], "text": text, "n_tables": n, "source": "pmc_jats"}))
                status[c["pmcid"]] = "kept"
    with _lock:
        with open(done_log, "a") as f:
            for k, s in status.items():
                f.write(json.dumps({"pmcid": k, "status": s}) + "\n")
    out: dict = {}
    for s in status.values():
        out[s] = out.get(s, 0) + 1
    return out


CASE_TITLE = re.compile(r"(?i)case report|case series|a case|two cases|three cases|report of|cases? of|patient")
FOLLOW_OCC = re.compile(r"(?i)(follow[- ]?up|months?|year)[^.]{0,200}(occlu|recanal|recurr|remnant|residu|obliterat|"
                        r"raymond|o.?kelly|filling)|(occlu|recanal|recurr|remnant|residu|obliterat|filling)[^.]{0,200}"
                        r"(follow[- ]?up|\d+\s*months?|\d+\s*years?)")


def case_text(xml: bytes) -> str:
    """Case reports and small series that describe patients in prose: title, abstract and the case sections."""
    root = ET.fromstring(xml)
    title = _txt(root.find(".//article-title"))
    abstract = _txt(root.find(".//abstract"))
    secs = []
    for sec in root.iter("sec"):
        head = _txt(sec.find("title")).lower()
        if re.search(r"case|patient|present|illustrat|result|follow", head):
            secs.append("[SECTION] " + _txt(sec.find("title")) + ": " + " ".join(_txt(p) for p in sec.findall("p")))
    body = "\n".join(dict.fromkeys(secs))
    if not FOLLOW_OCC.search(abstract + " " + body):
        return ""
    return ("[TITLE] " + title + "\n[ABSTRACT] " + abstract + "\n" + body)[:30000]


def cases_batch(batch: list[dict], outdir, done_log) -> dict:
    ids = ",".join(c["pmcid"].removeprefix("PMC") for c in batch)
    raw = _get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&retmode=xml&id=" + ids,
               timeout=240)
    by_id = {c["pmcid"].removeprefix("PMC"): c for c in batch}
    status = {c["pmcid"]: "no_xml" for c in batch}
    try:
        root = ET.fromstring(raw) if raw else None
    except ET.ParseError:
        root = None
    for art in (root.iter("article") if root is not None else []):
        pmc = next((_txt(i) for i in art.iter("article-id") if i.get("pub-id-type") in ("pmc", "pmcid")), "")
        c = by_id.get(pmc.removeprefix("PMC"))
        if c is None:
            continue
        text = case_text(ET.tostring(art))
        status[c["pmcid"]] = "no_followup_text"
        if text and c.get("pmid"):
            (outdir / f"{c['pmid']}.json").write_text(json.dumps(
                {"pmid": c["pmid"], "pmcid": c["pmcid"], "text": text, "source": "pmc_jats_case"}))
            status[c["pmcid"]] = "kept"
    with _lock:
        with open(done_log, "a") as f:
            for k, s in status.items():
                f.write(json.dumps({"pmcid": k, "status": s}) + "\n")
    out: dict = {}
    for s in status.values():
        out[s] = out.get(s, 0) + 1
    return out


def tables_one(c: dict, outdir, done_log) -> str:
    raw = _get(EPMC + f"{c['pmcid']}/fullTextXML")
    status = "no_xml"
    if raw:
        try:
            text, n = source_text(raw)
        except ET.ParseError:
            text, n = "", 0
        status = "no_case_table"
        if n and c.get("pmid"):
            (outdir / f"{c['pmid']}.json").write_text(json.dumps({"pmid": c["pmid"], "pmcid": c["pmcid"],
                                                                  "text": text, "n_tables": n,
                                                                  "source": "europepmc_jats"}))
            status = "kept"
    with _lock:
        with open(done_log, "a") as f:
            f.write(json.dumps({"pmcid": c["pmcid"], "status": status}) + "\n")
    return status


# ------------------------------------------------------------------ supplementary spreadsheets / documents

SUPPL_EXT = re.compile(r"(?i)\.(xlsx|xls|csv|tsv|docx|txt)$")
MAX_ZIP = 60_000_000


def sheet_tables(name: str, data: bytes) -> list[tuple[str, list[list[str]]]]:
    """Every table in a supplementary file as (label, rows of cell strings)."""
    import io
    out = []
    low = name.lower()
    try:
        if low.endswith(".xlsx"):
            import openpyxl
            wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
            for ws in wb.worksheets:
                rows = [["" if v is None else str(v).strip() for v in r] for r in ws.iter_rows(values_only=True)]
                out.append((f"{name}::{ws.title}", [r for r in rows if any(r)][:5000]))
        elif low.endswith(".xls"):
            import xlrd
            wb = xlrd.open_workbook(file_contents=data)
            for ws in wb.sheets():
                rows = [[str(ws.cell_value(i, j)).strip() for j in range(ws.ncols)] for i in range(min(ws.nrows, 5000))]
                out.append((f"{name}::{ws.name}", [r for r in rows if any(r)]))
        elif low.endswith((".csv", ".tsv", ".txt")):
            import csv
            txt = data.decode("utf-8", "replace")
            dialect = "excel-tab" if low.endswith(".tsv") or txt.count("\t") > txt.count(",") else "excel"
            out.append((name, [r for r in csv.reader(io.StringIO(txt), dialect) if any(r)][:5000]))
        elif low.endswith(".docx"):
            import docx
            d = docx.Document(io.BytesIO(data))
            for i, t in enumerate(d.tables):
                out.append((f"{name}::table{i + 1}", [[c.text.strip() for c in r.cells] for r in t.rows]))
    except Exception:
        return out
    return out


def is_patient_sheet(rows: list[list[str]]) -> bool:
    if len(rows) < 11:
        return False
    head = " ".join(" ".join(r) for r in rows[:3])
    return bool(OCC.search(head))


S3 = "https://pmc-oa-opendata.s3.amazonaws.com/"


def suppl_one(c: dict, outdir, done_log) -> str:
    """Supplementary files from the PMC Open Access bucket on AWS (s3://pmc-oa-opendata, public, no credentials):
    list the article's keys, take its latest version, download only spreadsheet/table/document files."""
    status, kept = "no_file", 0
    pmc = c["pmcid"]
    raw = _get(S3 + "?list-type=2&prefix=" + pmc + ".", timeout=60)
    keys = re.findall(r"<Key>([^<]+)</Key><LastModified>[^<]*</LastModified><ETag>[^<]*</ETag>"
                      r"(?:<Checksum[^<]*</Checksum\w*>)*.*?<Size>(\d+)</Size>", raw.decode() if raw else "")
    if keys:
        latest = max(k.split("/")[0] for k, _ in keys)
        files = [(k, int(s)) for k, s in keys if k.startswith(latest + "/") and SUPPL_EXT.search(k)
                 and not re.search(rf"/{pmc}\.\d+\.txt$", k) and int(s) <= 8_000_000]
        status = "no_patient_sheet" if files else "no_file"
        for k, _ in files:
            data = _get(S3 + urllib.parse.quote(k), timeout=120)
            if not data:
                continue
            for label, rows in sheet_tables(k.split("/", 1)[1], data):
                if is_patient_sheet(rows):
                    kept += 1
                    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", label)[:120]
                    (outdir / f"{c['pmid'] or pmc}__{safe}.json").write_text(json.dumps(
                        {"pmid": c.get("pmid"), "pmcid": pmc, "label": label, "title": c.get("title"),
                         "rows": rows}))
        if kept:
            status = "kept"
    with _lock:
        with open(done_log, "a") as f:
            f.write(json.dumps({"pmcid": pmc, "status": status, "sheets": kept}) + "\n")
    return status


def suppl_one_epmc(c: dict, outdir, done_log) -> str:
    import io
    import zipfile
    status, kept = "no_file", 0
    raw = _get(EPMC + f"{c['pmcid']}/supplementaryFiles", timeout=180)
    if raw and len(raw) <= MAX_ZIP:
        try:
            z = zipfile.ZipFile(io.BytesIO(raw))
            status = "no_patient_sheet"
            for info in z.infolist():
                if not SUPPL_EXT.search(info.filename) or info.file_size > 30_000_000:
                    continue
                for label, rows in sheet_tables(info.filename, z.read(info)):
                    if is_patient_sheet(rows):
                        kept += 1
                        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", label)[:120]
                        (outdir / f"{c['pmid'] or c['pmcid']}__{safe}.json").write_text(json.dumps(
                            {"pmid": c.get("pmid"), "pmcid": c["pmcid"], "label": label, "title": c.get("title"),
                             "rows": rows}))
            if kept:
                status = "kept"
        except zipfile.BadZipFile:
            status = "bad_zip"
    elif raw:
        status = "too_big"
    with _lock:
        with open(done_log, "a") as f:
            f.write(json.dumps({"pmcid": c["pmcid"], "status": status, "sheets": kept}) + "\n")
    return status


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("search", "tables", "cases", "suppl", "suppl_text", "extract", "verify"))
    ap.add_argument("--source", choices=("tables", "suppl", "cases"), default="tables",
                    help="extract/verify: in-text case tables or supplementary tables")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    h = subdir("harvest")
    ft = h / "fulltext"
    ft.mkdir(parents=True, exist_ok=True)
    if a.cmd == "search":
        res = search()
        with open(h / "candidates.jsonl", "w") as f:
            for r in res:
                f.write(json.dumps(r) + "\n")
        print(json.dumps({"candidates": len(res), "with_suppl": sum(r["suppl"] for r in res)}))
    elif a.cmd == "tables":
        cands = [json.loads(x) for x in open(h / "candidates.jsonl")]
        log = h / "tables_done.jsonl"
        done = {json.loads(x)["pmcid"] for x in open(log)} if log.exists() else set()
        todo = [c for c in cands if c["pmcid"] not in done][: a.limit or None]
        counts: dict = {}
        batches = [todo[i:i + 50] for i in range(0, len(todo), 50)]
        with cf.ThreadPoolExecutor(min(a.workers, 3)) as pool:
            for n, res in enumerate(pool.map(lambda b: tables_batch(b, ft, log), batches), 1):
                for k, v in res.items():
                    counts[k] = counts.get(k, 0) + v
                print(json.dumps({"batches": n, "of": len(batches), **counts}), flush=True)
        print(json.dumps({"done": len(todo), **counts}))
    elif a.cmd == "suppl":
        sd = h / "suppl"
        sd.mkdir(exist_ok=True)
        cands = [json.loads(x) for x in open(h / "candidates.jsonl")]  # S3 listing is cheap: check every paper
        log = h / "suppl_done.jsonl"
        done = {json.loads(x)["pmcid"] for x in open(log)} if log.exists() else set()
        todo = [c for c in cands if c["pmcid"] not in done][: a.limit or None]
        counts = {}
        with cf.ThreadPoolExecutor(a.workers) as pool:
            for n, s in enumerate(pool.map(lambda c: suppl_one(c, sd, log), todo), 1):
                counts[s] = counts.get(s, 0) + 1
                if n % 50 == 0:
                    print(json.dumps({"done": n, "of": len(todo), **counts}), flush=True)
        print(json.dumps({"done": len(todo), **counts}))
    elif a.cmd == "cases":
        cd = h / "fulltext_cases"
        cd.mkdir(exist_ok=True)
        have = {p.stem for p in ft.glob("*.json")}
        cands = [c for c in (json.loads(x) for x in open(h / "candidates.jsonl"))
                 if c.get("pmid") and c["pmid"] not in have]  # prose cases: any paper without a case table
        log = h / "cases_done.jsonl"
        done = {json.loads(x)["pmcid"] for x in open(log)} if log.exists() else set()
        todo = [c for c in cands if c["pmcid"] not in done][: a.limit or None]
        counts = {}
        batches = [todo[i:i + 50] for i in range(0, len(todo), 50)]
        with cf.ThreadPoolExecutor(3) as pool:
            for n, res in enumerate(pool.map(lambda b: cases_batch(b, cd, log), batches), 1):
                for k, v in res.items():
                    counts[k] = counts.get(k, 0) + v
                print(json.dumps({"batches": n, "of": len(batches), **counts}), flush=True)
        print(json.dumps({"candidates": len(cands), **counts}))
    elif a.cmd == "suppl_text":
        print(json.dumps(suppl_text(h)))
    elif a.cmd == "extract":
        from .patient_tables import extract_one
        ex = subdir("extractions/patients_harvest" + ("" if a.source == "tables" else "_" + a.source))
        if a.source != "tables":
            ft = h / f"fulltext_{a.source}"
        files = sorted(p for p in ft.glob("*.json") if not p.name.startswith("._"))[: a.limit or None]
        counts = {}
        with cf.ThreadPoolExecutor(a.workers) as pool:
            futs = [pool.submit(extract_one, r["pmid"], r["text"], ex)
                    for r in (json.loads(p.read_text()) for p in files)]
            for n, fu in enumerate(cf.as_completed(futs), 1):
                s = fu.result()
                counts[s] = counts.get(s, 0) + 1
                if n % 20 == 0:
                    print(json.dumps({"done": n, "of": len(files), **counts}), flush=True)
        print(json.dumps({"done": len(files), **counts}))
    else:
        from .patient_tables import verify
        if a.source != "tables":
            ft = h / f"fulltext_{a.source}"
        res = verify(subdir("extractions/patients_harvest" + ("" if a.source == "tables" else "_" + a.source)), ft)
        res["patients"], dropped = drop_review_rows(res["patients"])
        res["reasons"]["review_row"] = dropped
        res["patients"], copied = drop_copied_followups(res["patients"])
        res["reasons"]["copied_followup_outcomes"] = copied
        name = "patient_rows_harvest" + ("" if a.source == "tables" else "_" + a.source) + ".json"
        (subdir("datasets") / name).write_text(json.dumps(res, indent=1))
        print(json.dumps({"admitted": len(res["patients"]), "papers": len(res["papers"]),
                          "reasons": res["reasons"]}, indent=1))


def suppl_text(h) -> dict:
    """Supplementary case tables -> extraction source text per paper (tables as ' | ' rows, then the title)."""
    out = h / "fulltext_suppl"
    out.mkdir(exist_ok=True)
    by: dict[str, list[dict]] = {}
    for f in sorted((h / "suppl").glob("*.json")):
        if f.name.startswith("._"):
            continue
        d = json.loads(f.read_text())
        if d.get("pmid"):
            by.setdefault(d["pmid"], []).append(d)
    for pmid, ds in by.items():
        parts = ["[TITLE] " + (ds[0].get("title") or "")]
        for d in ds:
            rows = [[re.sub(r"\s+", " ", c) for c in r] for r in d["rows"][:400]]
            parts.append(f"[TABLE] Supplementary {d['label']}\n" + "\n".join(" | ".join(r) for r in rows))
        (out / f"{pmid}.json").write_text(json.dumps({"pmid": pmid, "pmcid": ds[0]["pmcid"],
                                                      "text": "\n\n".join(parts)[:MAX_CHARS],
                                                      "source": "pmc_oa_supplement"}))
    return {"papers": len(by), "tables": sum(len(v) for v in by.values())}


CITED = re.compile(r"(?i)\bet al\b|\[\s*\d+(\s*[,–-]\s*\d+)*\s*\]|\b(19[89]\d|20[0-3]\d)\s*\|")


def drop_review_rows(patients: list[dict]) -> tuple[list[dict], int]:
    """Literature-review tables repeat patients published elsewhere (a row citing 'Smith et al', a reference number
    or a publication-year column). Those patients belong to their original paper, so they are dropped here."""
    keep = [p for p in patients if not CITED.search(str(p.get("evidence") or ""))]
    return keep, len(patients) - len(keep)


def drop_copied_followups(patients: list[dict]) -> tuple[list[dict], int]:
    """A follow-up grade identical to the end-of-procedure grade must appear in its own cell of the patient's row;
    otherwise the model copied the immediate grade forward (often from a '+/-' recurrence column) and the follow-up
    is not an observation. Such follow-ups are removed; patients left with no outcome are dropped."""
    out, removed = [], 0
    for p in patients:
        cells = [c.strip().lower() for c in str(p.get("evidence") or "").split("|")]
        imm = {str(o.get("grade") or "").strip().lower() for o in p["outcomes"] if o["months"] == 0}
        keep = []
        for o in p["outcomes"]:
            g = str(o.get("grade") or "").strip().lower()
            if o["months"] > 0 and g in imm and sum(c == g or g in c for c in cells) < 2:
                removed += 1
                continue
            keep.append(o)
        if keep:
            out.append({**p, "outcomes": keep})
    return out, removed


if __name__ == "__main__":
    main()
