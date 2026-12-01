"""Build the public literature corpus (PubMed abstracts + PMC open-access ids).

Generic public queries only; nothing project-specific is sent.
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from .storage import subdir

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"

BASE_QUERY = (
    '(intracranial aneurysm*[tiab] OR cerebral aneurysm*[tiab] OR brain aneurysm*[tiab]) AND '
    '("complete occlusion"[tiab] OR "adequate occlusion"[tiab] OR "Raymond"[tiab] OR "O\'Kelly"[tiab] OR '
    '"WEB Occlusion Scale"[tiab] OR "angiographic outcome*"[tiab] OR "occlusion rate*"[tiab] OR '
    'recanalization[tiab] OR retreatment[tiab] OR "residual aneurysm"[tiab]) AND 2005:2026[dp] AND english[la] '
    'NOT (case reports[pt] OR review[pt] OR comment[pt] OR editorial[pt] OR letter[pt] OR systematic review[pt])'
)

OCCLUSION_RE = re.compile(
    r"(complete(ly)? occlu|adequate occlu|raymond|o'kelly|okm|wos|occlusion rate|recanali[sz]|retreat|residual|"
    r"total occlusion|near-complete|neck remnant|occlu(ded|sion)|obliterat|bic[eê]tre|\bboss\b|\bwos\b)",
    re.I,
)
NUMBER_RE = re.compile(r"\d+(\.\d+)?\s*%|\(\s*\d+\s*/\s*\d+|\d+\s+of\s+\d+")


def _get(url: str, params: dict, tries: int = 4) -> bytes:
    full = url + "?" + urllib.parse.urlencode({**params, "tool": "seldinger-outcomes"})
    for i in range(tries):
        try:
            with urllib.request.urlopen(full, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code < 500 and e.code != 429 or i == tries - 1:  # 4xx other than rate limiting is permanent
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):  # transient network errors
            if i == tries - 1:
                raise
        time.sleep(2 * (i + 1))  # back off before every retry, including 5xx/429
    raise RuntimeError("unreachable")


def search_ids(query: str = BASE_QUERY) -> list[str]:
    head = json.loads(_get(EUTILS + "esearch.fcgi", {"db": "pubmed", "term": query, "retmode": "json", "retmax": 0}))
    count = int(head["esearchresult"]["count"])
    ids: list[str] = []
    for start in range(0, count, 9000):
        r = json.loads(_get(EUTILS + "esearch.fcgi", {"db": "pubmed", "term": query, "retmode": "json",
                                                       "retmax": 9000, "retstart": start}))
        ids += r["esearchresult"]["idlist"]
        time.sleep(0.4)
    return ids


def _text(el) -> str:
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip() if el is not None else ""


def parse_articles(xml_bytes: bytes) -> list[dict]:
    root = ET.fromstring(xml_bytes)
    out = []
    for art in root.findall("PubmedArticle"):
        pmid = art.findtext("MedlineCitation/PMID")
        a = art.find("MedlineCitation/Article")
        parts = []
        for ab in a.findall("Abstract/AbstractText"):
            label = ab.get("Label")
            t = _text(ab)
            parts.append(f"{label}: {t}" if label else t)
        year = art.findtext("MedlineCitation/Article/Journal/JournalIssue/PubDate/Year") or \
            (art.findtext("MedlineCitation/Article/Journal/JournalIssue/PubDate/MedlineDate") or "")[:4]
        ids = {i.get("IdType"): i.text for i in art.findall("PubmedData/ArticleIdList/ArticleId")}
        out.append({
            "pmid": pmid,
            "title": _text(a.find("ArticleTitle")),
            "abstract": " ".join(parts),
            "journal": a.findtext("Journal/ISOAbbreviation") or a.findtext("Journal/Title"),
            "year": int(year) if year.isdigit() else None,
            "pub_types": [_text(p) for p in a.findall("PublicationTypeList/PublicationType")],
            "doi": ids.get("doi"),
            "pmcid": ids.get("pmc"),
        })
    return out


def fetch(ids: list[str]) -> list[dict]:
    recs = []
    for i in range(0, len(ids), 200):
        xml = _get(EUTILS + "efetch.fcgi", {"db": "pubmed", "id": ",".join(ids[i:i + 200]), "retmode": "xml"})
        recs += parse_articles(xml)
        time.sleep(0.4)
    return recs


def is_quantitative(rec: dict) -> bool:
    ab = rec.get("abstract") or ""
    return bool(OCCLUSION_RE.search(ab)) and len(NUMBER_RE.findall(ab)) >= 1


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="corpus/pubmed.jsonl")
    args = ap.parse_args(argv)
    ids = search_ids()
    recs = fetch(ids)
    for r in recs:
        r["quantitative"] = is_quantitative(r)
    path = subdir("corpus") / args.out.split("/")[-1]
    with open(path, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    meta = {"query": BASE_QUERY, "n_ids": len(ids), "n_records": len(recs),
            "n_quantitative": sum(r["quantitative"] for r in recs),
            "retrieved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (path.parent / "pubmed.meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
