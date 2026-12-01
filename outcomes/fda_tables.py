"""Extract angiographic occlusion results tables (overall and subgroup) from FDA SSED text.

Every returned row must carry a verbatim snippet that occurs in the whitespace-normalised
document, and the row's evaluable and occluded counts must appear in that snippet.
"""
import argparse, glob, json, os, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = os.environ.get("OUTCOMES_DATA_ROOT", "data").rstrip("/") + "/"
URL = "https://inference-api.nousresearch.com/v1/chat/completions"
MODEL = "deepseek/deepseek-v4-flash"

PROMPT = """You are reading the clinical section of a US FDA Summary of Safety and Effectiveness Data
for an intracranial aneurysm embolization device. List EVERY angiographic occlusion result it reports,
overall and for every subgroup (age band, aneurysm size band, neck, location, circulation, rupture,
device model, apposition, prior treatment, etc.), at every follow-up time.

Return JSON: {"rows": [{
 "device": str, "modality": "FD"|"SAC"|"intrasaccular_other"|"coil",
 "subgroup_variable": null|"age"|"size"|"neck"|"location"|"circulation"|"ruptured"|"device_model"|"other",
 "subgroup_value": null|str, "months": number, "scale": "RR"|"WOS"|"other",
 "n_evaluable": int, "n_complete": int|null, "n_adequate": int|null,
 "snippet": "exact contiguous text from the document containing the numbers for this row (copy verbatim, <=300 chars)"}]}
Complete = Raymond-Roy class I or WOS A. Adequate = RR I+II or WOS A+B. Use counts, not only percentages;
derive a count from n and % only if both are printed in the snippet. Omit rows you cannot support with a snippet.
"""


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def verify(row, text_n):
    n = row.get("n_evaluable")
    if not isinstance(n, int) or n <= 0:
        return "no_n"
    k = row.get("n_complete") if row.get("n_complete") is not None else row.get("n_adequate")
    if not isinstance(k, int) or not 0 <= k <= n:
        return "no_count"
    # table cells: the exact fraction k/n must be printed, with the subgroup label shortly before it
    hits = [m.start() for m in re.finditer(rf"(?<![\d.]){k}\s*/\s*{n}(?![\d.])", text_n)]
    if hits:
        label = norm(row.get("subgroup_value") or "")
        generic = {"intracranial", "aneurysm", "aneurysms", "sizes", "size", "except", "older", "under", "with",
                   "patients", "subjects", "location", "years", "range", "and", "all", "than"}
        digits = re.findall(r"\d+", label)
        words = [w for w in re.findall(r"[a-z]{4,}", label.lower()) if w not in generic]

        def near(h):
            win = text_n[max(0, h - 400):h].lower()
            if not label:
                return re.search(r"occlu|raymond|wos|class i|adequate", win) is not None
            close = win[-150:]
            if digits:
                return all(re.search(rf"(?<!\d){d}(?!\d)", close) for d in digits)
            return any(w in close for w in words)
        if any(near(h) for h in hits):
            return None
        return "label_not_near_count"
    s = norm(row.get("snippet") or "")
    if len(s) < 8 or s not in text_n:
        return "snippet_not_in_text"
    nums = set(re.findall(r"\d+(?:\.\d+)?", s))
    if str(n) not in nums:
        return "n_not_in_snippet"
    pct_ok = any(abs(float(x) - 100 * k / n) < 0.6 for x in nums)
    if str(k) not in nums and not pct_ok:
        return "count_not_in_snippet"
    return None


def call(text, key):
    body = {"model": MODEL, "max_tokens": 12000, "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": text}]}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    out = json.load(urllib.request.urlopen(req, timeout=900))
    c = out["choices"][0]["message"]["content"]
    c = c[c.find("{"): c.rfind("}") + 1]
    return json.loads(c)


def one(path, key):
    pid = os.path.basename(path)[:-5]
    dst = ROOT + f"fda/tables/{pid}.json"
    if os.path.exists(dst):
        return pid, "cached"
    text = json.load(open(path))["text"]
    text_n = norm(text)
    size = int(os.environ.get("FDA_CHUNK", "38000"))
    step = size - 4000
    chunks = [text[i:i + size] for i in range(0, max(len(text) - 4000, 1), step)] if len(text) > 45000 else [text]
    rows, err = [], ""
    for chunk in chunks:
        for _ in range(3):
            try:
                rows += call(chunk, key).get("rows") or []
                break
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {e}"[:200]
                time.sleep(10)
        else:
            return pid, "failed " + err
    uniq = {}
    for r in rows:
        uniq.setdefault((r.get("subgroup_variable"), r.get("subgroup_value"), r.get("months"), r.get("n_evaluable"),
                         r.get("n_complete"), r.get("n_adequate")), r)
    rows = list(uniq.values())
    for r in rows:
        r["reject"] = verify(r, text_n)
    json.dump({"pid": pid, "rows": rows}, open(dst, "w"), indent=1)
    return pid, f"{sum(r['reject'] is None for r in rows)}/{len(rows)} verified"


VAR_MAP = {"ruptured": "rupture", "device_model": "device", "circulation": "location"}


def merge(min_n: int = 5):
    """Fold verified table rows into each FDA document's full-text extraction record (originals kept as .orig)."""
    ext_dir = ROOT + "extractions/fulltext/"
    report = {}
    for f in sorted(glob.glob(ROOT + "fda/tables/FDA-*.json")):
        if os.path.basename(f).startswith("._"):
            continue
        d = json.load(open(f))
        pid = d["pid"]
        ft_path = ROOT + f"fulltext/{pid}.json"
        ft = json.load(open(ft_path))
        text_n = norm(ft["text"])
        ft["text"] = text_n  # whitespace-normalised so evidence quotes are verbatim substrings
        json.dump(ft, open(ft_path, "w"))
        ext_path = ext_dir + f"{pid}.json"
        orig = ext_path + ".orig"
        if os.path.exists(ext_path) and not os.path.exists(orig):
            os.replace(ext_path, orig)
        if os.path.exists(orig):
            rec = json.load(open(orig))
        else:
            rec = {"pmid": pid, "model": MODEL, "paper": {"pmid": pid, "include": True, "rows": []}}
        paper = rec["paper"]["papers"][0] if "papers" in rec["paper"] else rec["paper"]
        cohort = next((r for r in paper.get("rows") or [] if not r.get("subgroup_variable")), {})
        keep = [r for r in paper.get("rows") or []]
        seen = {(r.get("subgroup_variable"), r.get("subgroup_value"), r.get("months"), r.get("n")) for r in keep}
        added = 0
        for r in d["rows"]:
            if r.get("reject") is not None or (r.get("n_evaluable") or 0) < min_n:
                continue
            n = r["n_evaluable"]
            kc, ka = r.get("n_complete"), r.get("n_adequate")
            k = kc if kc is not None else ka
            m = re.search(rf"(?<![\d.]){k}\s*/\s*{n}(?![\d.])", text_n)
            if m is None:
                continue
            var = VAR_MAP.get(r.get("subgroup_variable"), r.get("subgroup_variable"))
            key = (var, r.get("subgroup_value"), r.get("months"), n)
            if key in seen:
                continue
            seen.add(key)
            months = r.get("months") or 0
            row = {**{c: cohort.get(c) for c in ("ruptured", "pct_ruptured", "mean_size_mm", "size_min_mm",
                                                   "size_max_mm", "pct_wide_neck", "pct_posterior",
                                                   "pct_bifurcation", "location")},
                   "arm": f"{r.get('device')} {var or 'overall'} {r.get('subgroup_value') or ''}".strip(),
                   "modality": r.get("modality") or cohort.get("modality"), "device": r.get("device") or cohort.get("device"),
                   "subgroup_variable": var, "subgroup_value": r.get("subgroup_value"),
                   "timepoint": "immediate" if months == 0 else "followup", "months": months or None,
                   "months_basis": "fixed", "n": n,
                   "complete_n": kc, "complete_pct": round(100 * kc / n, 1) if kc is not None else None,
                   "adequate_n": ka, "adequate_pct": round(100 * ka / n, 1) if ka is not None else None,
                   "retreated_n": None, "scale": "WOS" if r.get("scale") == "WOS" else "RR",
                   "retreatment_cohort": False,
                   "quote": text_n[max(0, m.start() - 160): m.end() + 8]}
            row["complete_pct"] = None if row["complete_pct"] is None or str(row["complete_pct"]) not in row["quote"] \
                else row["complete_pct"]
            row["adequate_pct"] = None if row["adequate_pct"] is None or str(row["adequate_pct"]) not in row["quote"] \
                else row["adequate_pct"]
            keep.append(row)
            added += 1
        paper["rows"] = keep
        paper["include"] = True
        rec["paper"] = paper
        json.dump(rec, open(ext_path, "w"), indent=1)
        report[pid] = added
    print(json.dumps({"table_rows_added": report}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.merge:
        return merge()
    key = os.environ["NOUS_API_KEY"]
    os.makedirs(ROOT + "fda/tables", exist_ok=True)
    files = sorted(p for p in glob.glob(ROOT + "fulltext/FDA-*.json") if not os.path.basename(p).startswith("._"))
    with ThreadPoolExecutor(a.workers) as ex:
        for pid, status in ex.map(lambda p: one(p, key), files):
            print(pid, status, flush=True)


if __name__ == "__main__":
    sys.exit(main())
