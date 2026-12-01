"""Cross-validated choice between two decider versions per device class and outcome.

For held-out fold i, the version is chosen by AUC on the pooled out-of-paper predictions of the other four folds
(both versions scored on the same patients); fold i's patients are then scored with the chosen version. No patient
influences the choice of the model that predicts it. Writes decider/<a>/benchmark_select/results.{json,md}.

  python -m outcomes.decider.select_cv --a v9 --b v10 --folds 5
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy.special import expit

from ..storage import subdir
from .benchmark import CLASS, evaluate, last_followup
from .published import auc
from .score import margins, read_jsonl


def fold_preds(version: str, split: str, arm: str = "s0"):
    r = subdir(f"decider/{version}")
    path, lg = r / "data" / f"{split}.jsonl", r / "results" / f"out-{arm}" / f"logits_ft_{split}.jsonl"
    if not path.exists() or not lg.exists():
        return [], {}
    temp = json.loads((r / f"scores-{arm}.json").read_text())["candidates"]["decider_ft"]["temperature"]
    d = read_jsonl(path)
    md = margins(lg)
    return d, {(ex["id"], k): float(expit(md[ex["id"]][k] / temp)) for ex in d for k in ex["obs"]}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="v9")
    ap.add_argument("--b", default="v10")
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args(argv)
    results, choices = [], []
    for split, post in (("papers", False), ("papers_post", True)):
        data, fold_of, pa, pb = [], {}, {}, {}
        for f in range(a.folds):
            da, xa = fold_preds(f"{a.a}f{f}", split)
            db, xb = fold_preds(f"{a.b}f{f}", split)
            ids_b = {ex["id"] for ex in db}
            for ex in da:
                if ex["id"] in ids_b:
                    fold_of[ex["id"]] = f
                    data.append(ex)
            pa.update(xa)
            pb.update(xb)
        groups: dict = {}
        for ex, k, yv in last_followup(data):
            cls = CLASS.get(k.split("|")[1])
            if cls and (ex["id"], k) in pa and (ex["id"], k) in pb:
                groups.setdefault((cls, k.split("|")[0]), []).append((ex, k, yv))
        for (cls, outcome), items in sorted(groups.items()):
            chosen = {}
            for f in range(a.folds):
                rest = [t for t in items if fold_of[t[0]["id"]] != f]
                y = np.array([t[2] for t in rest])
                if len(y) < 15 or y.min() == y.max():
                    pick = a.b
                else:
                    sa = auc(y, np.array([pa[(t[0]["id"], t[1])] for t in rest])) or 0.5
                    sb = auc(y, np.array([pb[(t[0]["id"], t[1])] for t in rest])) or 0.5
                    pick = a.a if sa > sb else a.b
                chosen[f] = pick
            sel = {(ex["id"], k): (pa if chosen[fold_of[ex["id"]]] == a.a else pb)[(ex["id"], k)] for ex, k, _ in items}
            r = evaluate(items, {"Decider": sel, a.a: {x: pa[x] for x in sel}, a.b: {x: pb[x] for x in sel}}, post)
            if r:
                results.append({"split": split, "class": cls, "outcome": outcome, "post": post, **r})
                choices.append({"split": split, "class": cls, "outcome": outcome, "chosen_by_fold": chosen})
    out = subdir(f"decider/{a.b}") / "benchmark_select"
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps({"results": results, "choices": choices}, indent=1))
    lines = [f"| Test set | Device | Outcome | n (not occluded) | Selected | {a.a} | {a.b} | Best published | "
             "Selected minus best [95% CI] | Choice by fold |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r, c in zip(results, choices):
        m, b = r["models"], r["best_published"]
        bp = f"{b} {m[b]['auc']:.2f}" if b else "none"
        dd = f"{m[b]['decider_minus']:+.2f} [{m[b]['diff_ci'][0]:+.2f}, {m[b]['diff_ci'][1]:+.2f}]" if b else ""
        ch = "".join("9" if v == a.a else "X" for v in c["chosen_by_fold"].values())
        lines.append(f"| {r['split']} | {r['class']} | {r['outcome']} | {r['n']} ({r['events_not_occluded']}) | "
                     f"{m['Decider']['auc']:.2f} | {m[a.a]['auc']:.2f} | {m[a.b]['auc']:.2f} | {bp} | {dd} | {ch} |")
    (out / "results.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
