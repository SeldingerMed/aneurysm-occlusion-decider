"""Fetch PMC open-access full text (BioC JSON) for corpus papers and build extraction source text.

Only the PMC OA subset is served by the BioC endpoint, which permits text mining. The source text keeps the
abstract, results-type sections and tables (as text), capped in length; extraction quotes are verified against it.
"""
from __future__ import annotations

import argparse
import html
import concurrent.futures as cf
import json
import re
import threading
import time
import urllib.request

from .storage import subdir

BIOC = "https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_json/{pmcid}/unicode"
KEEP_SECTIONS = re.compile(r"ABSTRACT|RESULTS?|TABLE|FIG|CONCL|SUPPL", re.I)
MAX_CHARS = 45000
MIN_INTERVAL_S = 0.4  # NCBI asks for <= 3 requests/s in aggregate
_rate_lock = threading.Lock()
_last_request = [0.0]


def _wait_turn() -> None:
    """Space requests across all worker threads."""
    with _rate_lock:
        delay = _last_request[0] + MIN_INTERVAL_S - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        _last_request[0] = time.monotonic()


def fetch_bioc(pmcid: str) -> dict | None:
    _wait_turn()
    try:
        with urllib.request.urlopen(BIOC.format(pmcid=pmcid), timeout=60) as r:
            raw = r.read()
    except Exception:
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    return data[0] if isinstance(data, list) and data else data if isinstance(data, dict) else None


def source_text(doc: dict) -> str:
    parts, seen = [], set()
    for d in doc.get("documents", []):
        for p in d.get("passages", []):
            inf = p.get("infons", {})
            sec = (inf.get("section_type") or "").upper()
            typ = (inf.get("type") or "").lower()
            if not KEEP_SECTIONS.search(sec) and sec not in ("TITLE",):
                continue
            if typ in ("ref", "footnote") or sec == "REF":
                continue
            txt = p.get("text") or ""
            if typ == "table" and inf.get("xml"):
                # flatten the table XML into row-wise text so numbers keep their row/column context
                xml = inf["xml"]
                rows = re.findall(r"<tr[^>]*>(.*?)</tr>", xml, re.S)
                txt = "\n".join(" | ".join(re.sub(r"<[^>]+>", "", c).strip() for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, re.S))
                                for row in rows)
            txt = re.sub(r"[ \t]+", " ", html.unescape(txt)).strip()
            if not txt or txt in seen:
                continue
            seen.add(txt)
            label = "TABLE" if typ == "table" else ("TABLE CAPTION" if typ == "table_caption" else sec)
            parts.append(f"[{label}] {txt}")
    text = "\n".join(parts)
    return text[:MAX_CHARS]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args(argv)
    corpus = [json.loads(l) for l in open(subdir("corpus") / "pubmed.jsonl")]
    todo = [r for r in corpus if r.get("pmcid") and r.get("quantitative")]
    out = subdir("fulltext")

    def one(r):
        path = out / f"{r['pmid']}.json"
        if path.exists() or (out / f"{r['pmid']}.unavailable").exists():
            return "cached"
        doc = fetch_bioc(r["pmcid"])
        if not doc:
            (out / f"{r['pmid']}.unavailable").write_text(r["pmcid"])
            return "unavailable"
        txt = source_text(doc)
        if len(txt) < 1500:
            (out / f"{r['pmid']}.unavailable").write_text("too short")
            return "short"
        path.write_text(json.dumps({"pmid": r["pmid"], "pmcid": r["pmcid"], "text": txt}))
        return "ok"

    counts: dict[str, int] = {}
    with cf.ThreadPoolExecutor(args.workers) as ex:
        for st in ex.map(one, todo):
            counts[st] = counts.get(st, 0) + 1
    print(json.dumps({"candidates": len(todo), **counts}))


if __name__ == "__main__":
    main()
