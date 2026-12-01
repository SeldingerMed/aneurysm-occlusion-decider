"""Score the decision model against the baselines on identical held-out data.

    python -m outcomes.decider.score --version v0

Reads decider/<version>/results/out/logits_<phase>_<split>.jsonl (phase zs = released checkpoint, ft = fine-tuned),
fits a single temperature for each phase on the validation studies, and writes decider/<version>/scores.json:
held-out literature rows (test studies) and the external patient-level cohort, for meta-regression, gradient
boosting, the released decider and the fine-tuned decider.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit

from ..storage import subdir
from .metrics import fit_temperature, patient_scores, row_scores


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def margins(logits_path: Path) -> dict[str, dict[str, float]]:
    """id -> question key -> logit(true) - logit(false), before temperature."""
    return {r["id"]: {k: float(v[1] - v[0]) for k, v in r["logits"].items()} for r in read_jsonl(logits_path)}


def decider_rows(examples: list[dict], m: dict, T: float, ev: list[dict]) -> list[float | None]:
    acc = defaultdict(list)
    for ex in examples:
        for key, ri in ex["row_index"].items():
            if ex["id"] in m and key in m[ex["id"]]:
                acc[(ri, key.split("|")[0])].append(float(expit(m[ex["id"]][key] / T)))
    return [float(np.mean(acc[(e["row_index"], e["outcome"])])) if acc.get((e["row_index"], e["outcome"])) else None
            for e in ev]


def fit_temperature_groups(examples: list[dict], m: dict) -> float:
    """Temperature minimising binomial cross-entropy of each validation cohort's mean probability vs its observed
    rate (the same quantity the group loss trains on, and independent of the teacher's per-patient labels)."""
    groups = defaultdict(list)
    meta = {}
    for ex in examples:
        for k, o in (ex.get("obs") or {}).items():
            if ex["id"] in m and k in m[ex["id"]]:
                g = (ex.get("cohort") or ex["id"], k)
                groups[g].append(m[ex["id"]][k])
                meta[g] = o
    if not groups:
        return 1.0
    keys = list(groups)
    rate = np.array([(meta[g]["y"] + 0.5) / (meta[g]["n"] + 1.0) for g in keys])
    wt = np.array([min(meta[g]["n"], 100) * meta[g].get("w", 1.0) for g in keys])
    best = (np.inf, 1.0)
    for T in np.exp(np.linspace(np.log(0.2), np.log(8.0), 161)):
        p = np.clip(np.array([np.mean(expit(np.asarray(groups[g]) / T)) for g in keys]), 1e-4, 1 - 1e-4)
        loss = float(np.sum(wt * -(rate * np.log(p) + (1 - rate) * np.log(1 - p))))
        if loss < best[0]:
            best = (loss, float(T))
    return best[1]


def external_block(examples: list[dict], m: dict, T: float) -> dict:
    from .build import external_scores
    recs = []
    for ex in examples:
        for k, o in ex["obs"].items():
            if ex["id"] in m and k in m[ex["id"]]:
                outcome, _, months = k.split("|")
                recs.append({"outcome": outcome, "months": float(months), "y": o["y"],
                             "p": float(expit(m[ex["id"]][k] / T))})
    return external_scores(recs, "p")


def score(root: Path, arm: str | None = None, zs_arm: str | None = None) -> dict:
    """arm: results/out-<arm> (v1 multi-arm jobs); None reads results/out (v0). Zero-shot logits come from zs_arm."""
    out_dir = root / "results" / (f"out-{arm}" if arm else "out")
    zs_dir = root / "results" / (f"out-{zs_arm}" if zs_arm else out_dir.name)
    ddir = root / "data"
    splits = sorted(p.stem for p in ddir.glob("*.jsonl") if p.stem != "train" and not p.name.startswith("._"))
    data = {s: read_jsonl(ddir / f"{s}.jsonl") for s in splits}
    external = [s for s in splits if s not in ("val", "test", "ipd", "ipd_nodemo")]
    ev = json.loads((root / "eval_rows.json").read_text())
    env = json.loads((out_dir / "env.json").read_text())
    phase_dir = {"zs": zs_dir, "ft": out_dir}
    T0 = float(env["temperature0"])
    res: dict = {"env": env, "candidates": {}}

    def rows_block(preds_of):
        blk = {}
        for o in ("complete", "adequate"):
            sel = [(e["y"], e["n"], e["w"], p) for e, p in zip(ev["test"], preds_of, strict=True)
                   if e["outcome"] == o and p is not None]
            blk[o] = row_scores(*zip(*sel)) if sel else None
        return blk

    base = json.loads((root / "baselines.json").read_text())
    for c in ("meta", "hgb"):
        res["candidates"][c] = {"test_rows": rows_block([e.get(f"pred_{c}") for e in ev["test"]]),
                                "ipd": base["ipd"][c]}
        for s in external:
            res["candidates"][c][s] = base.get("external", {}).get(s, {}).get(c)

    for phase in ("zs", "ft"):
        pdir = phase_dir[phase]
        if not (pdir / f"logits_{phase}_test.jsonl").exists():
            continue
        mv = margins(pdir / f"logits_{phase}_val.jsonl")
        if any("obs" in ex for ex in data["val"]):
            T = fit_temperature_groups(data["val"], mv)
        else:  # v0 data: soft targets only
            mm, tt, ww = [], [], []
            for ex in data["val"]:
                for k, t in ex["targets"].items():
                    if ex["id"] in mv and k in mv[ex["id"]]:
                        mm.append(mv[ex["id"]][k]); tt.append(t); ww.append(ex["weights"][k])
            T = fit_temperature(mm, tt, ww)
        mt = margins(pdir / f"logits_{phase}_test.jsonl")
        for label, temp in ((f"decider_{phase}", T), (f"decider_{phase}_T0", T0)):
            blk = {"temperature": temp, "test_rows": rows_block(decider_rows(data["test"], mt, temp, ev["test"]))}
            for split in ("ipd", "ipd_nodemo"):
                mi = margins(pdir / f"logits_{phase}_{split}.jsonl")
                ys, ps = [], []
                for p in data[split]:
                    k = next(iter(p["request"]["questions"]))
                    ys.append(p["occluded"]); ps.append(float(expit(mi[p["id"]][k] / temp)))
                blk[split] = patient_scores(ys, ps)
            for split in external:
                path = pdir / f"logits_{phase}_{split}.jsonl"
                if path.exists():
                    blk[split] = external_block(data[split], margins(path), temp)
            res["candidates"][label] = blk
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v0")
    ap.add_argument("--arm", help="results/out-<arm>; omit for single-run jobs (results/out)")
    ap.add_argument("--zs-arm", help="arm whose run also dumped the zero-shot logits")
    a = ap.parse_args(argv)
    root = subdir(f"decider/{a.version}")
    res = score(root, a.arm, a.zs_arm or a.arm)
    (root / (f"scores-{a.arm}.json" if a.arm else "scores.json")).write_text(json.dumps(res, indent=1))
    table = []
    for c, blk in res["candidates"].items():
        tr = blk["test_rows"]["complete"] or {}
        ta = blk["test_rows"]["adequate"] or {}
        ip = blk.get("ipd") or {}
        cel = (blk.get("celik") or {})
        table.append({"candidate": c, "rows_complete_dev": tr.get("deviance_per_aneurysm"),
                      "rows_complete_mae": tr.get("weighted_mae"), "rows_adequate_dev": ta.get("deviance_per_aneurysm"),
                      "ipd_auc": ip.get("auc"), "ipd_brier": ip.get("brier"), "ipd_logloss": ip.get("log_loss"),
                      "ipd_slope": ip.get("slope"),
                      **{f"celik_{k}_auc": v.get("auc") for k, v in cel.items()},
                      **{f"celik_{k}_brier": v.get("brier") for k, v in cel.items()}})
    print(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
