"""Extract outcome rows from abstracts with an OpenAI-compatible chat endpoint.

One request per abstract, resumable: each pmid's raw reply and parsed paper object are written to
<data>/extractions/raw/<pmid>.json. Verification (verify.py) runs afterwards and decides admission.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import re
import time
import urllib.request
from pathlib import Path

from .storage import subdir

import os as _os

# Any OpenAI-compatible endpoint; verification (verify.py) is deterministic whichever model extracts.
ENDPOINT = _os.environ.get("OUTCOMES_LLM_URL", "http://127.0.0.1:8000/v1/chat/completions")
MODEL = _os.environ.get("OUTCOMES_LLM_MODEL", "Qwen3.8-Flash-Next")
SPEC = (Path(__file__).resolve().parent.parent / "docs" / "EXTRACTION_SPEC.md").read_text()

SYSTEM = (
    "You extract structured data from medical abstracts for a meta-analysis. Follow the specification exactly. "
    "Output a single JSON paper object and nothing else.\n\n" + SPEC
)


# OUTCOMES_LLM=nous routes extraction to the Nous inference API (DeepSeek V4 Flash, key NOUS_API_KEY).
NOUS_ENDPOINT = "https://inference-api.nousresearch.com/v1/chat/completions"
NOUS_MODEL = "deepseek/deepseek-v4-flash"


def _call(messages: list[dict], max_tokens: int = 6000, effort: str = "low", timeout: int = 600) -> dict:
    import os
    headers = {"Content-Type": "application/json"}
    if os.environ.get("OUTCOMES_LLM") == "nous":
        url, body = NOUS_ENDPOINT, {"model": NOUS_MODEL, "messages": messages, "max_tokens": max_tokens,
                                    "temperature": 0}
        headers["Authorization"] = "Bearer " + os.environ["NOUS_API_KEY"]
    else:
        url, body = ENDPOINT, {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
                               "reasoning_effort": effort}
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def parse_json(text: str) -> dict:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if m:
        text = m.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in reply")
    return json.loads(text[start:end + 1])


def extract_one(rec: dict, outdir: Path, tries: int = 3, effort: str = "low") -> str:
    out = outdir / f"{rec['pmid']}.json"
    if out.exists():
        return "cached"
    if rec.get("fulltext"):
        user = (f"PMID: {rec['pmid']}\nYear: {rec.get('year')}\nTitle: {rec['title']}\n\n"
                "FULL-TEXT MODE: below is the article's open-access text (abstract, results, tables). Wherever the spec "
                "says 'abstract', read 'article text'. Prefer table and results numbers; add every subgroup row the "
                "tables report (size bins, rupture status, location, neck, device). Quotes must be exact substrings of "
                "the article text; for a table row, quote the table line itself.\n\n"
                f"Article text:\n{rec['fulltext']}\n\nReturn the paper object for this PMID as JSON.")
    else:
        user = (f"PMID: {rec['pmid']}\nYear: {rec.get('year')}\nTitle: {rec['title']}\n\nAbstract:\n{rec['abstract']}\n\n"
                "Return the paper object for this PMID as JSON.")
    last_err = None
    for attempt in range(tries):
        try:
            t0 = time.time()
            resp = _call([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}], effort=effort,
                         max_tokens=12000 if rec.get("fulltext") else 6000)
            msg = resp["choices"][0]["message"]
            paper = parse_json(msg.get("content") or "")
            paper["pmid"] = str(paper.get("pmid") or rec["pmid"])
            if paper["pmid"] != rec["pmid"]:
                raise ValueError("pmid mismatch in reply")
            tmp = out.with_suffix(".tmp")
            tmp.write_text(json.dumps({"pmid": rec["pmid"], "model": MODEL, "seconds": round(time.time() - t0, 1),
                                       "finish_reason": resp["choices"][0].get("finish_reason"),
                                       "usage": resp.get("usage"), "paper": paper}))
            tmp.replace(out)
            return "ok"
        except Exception as e:  # bounded retries, then record the failure
            last_err = f"{type(e).__name__}: {e}"[:300]
            time.sleep(3 * (attempt + 1))
    (outdir / f"{rec['pmid']}.failed").write_text(last_err or "unknown")
    return "failed"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pmids", default="")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--outdir", default="extractions/raw")
    ap.add_argument("--fulltext", action="store_true", help="extract from PMC OA full text instead of abstracts")
    args = ap.parse_args(argv)
    corpus_path = subdir("corpus") / "pubmed.jsonl"
    recs = [json.loads(l) for l in open(corpus_path)]
    recs = [r for r in recs if r.get("quantitative")]
    # drop duplicate records (errata/duplicate indexing) by normalised title, keeping the first pmid
    seen_titles: set[str] = set()
    uniq = []
    for r in recs:
        key = re.sub(r"[^a-z0-9]", "", (r.get("title") or "").lower())
        if key and key in seen_titles:
            continue
        seen_titles.add(key)
        uniq.append(r)
    recs = uniq
    if args.pmids:
        want = set(args.pmids.split(","))
        recs = [r for r in recs if r["pmid"] in want]
    if args.fulltext:
        ft = subdir("fulltext")
        with_ft = []
        for r in recs:
            f = ft / f"{r['pmid']}.json"
            if f.exists():
                with_ft.append(dict(r, fulltext=json.loads(f.read_text())["text"]))
        recs = with_ft
    # largest studies first, so a partial run still covers the most aneurysms
    from .batching import n_hint
    recs.sort(key=lambda r: -n_hint(r["abstract"]))
    if args.limit:
        recs = recs[: args.limit]
    outdir = subdir(args.outdir)
    counts: dict[str, int] = {}
    t0 = time.time()
    with cf.ThreadPoolExecutor(args.workers) as ex:
        for i, st in enumerate(ex.map(lambda r: extract_one(r, outdir, effort=args.effort), recs), 1):
            counts[st] = counts.get(st, 0) + 1
            if i % 25 == 0 or i == len(recs):
                print(json.dumps({"done": i, "of": len(recs), **counts, "elapsed_s": round(time.time() - t0)}), flush=True)


if __name__ == "__main__":
    main()
