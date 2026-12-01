"""Build the decision-model datasets, baselines and GPU job (all outputs on the Training HD).

    python -m outcomes.decider.build --version v0

Writes decider/<version>/:
  data/{train,val,test,ipd,ipd_nodemo}.jsonl   decider requests with soft targets (train/val) or outcomes (ipd)
  eval_rows.json                               held-out literature rows with observed y/n and baseline predictions
  baselines.json                               meta-regression and gradient-boosting scores on the same splits
  job/                                         self-contained GPU job (data + remote_train.py + run.sh)
  manifest.json                                sha256 of every file
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from ..fit import build_data, imputation_means
from ..model import Design, Model
from ..storage import subdir
from . import ipd as ipd_mod
from . import ipd_open, patient_tables, tabular
from .metrics import patient_scores, row_scores
from .synth import Teacher, build_examples, split_of

MODEL = "perplexity-ai/pplx-decider-flash-v1.3"
EVAL_K = 24
IPD_STUDY = {"design": "retrospective"}
REAL_TRAIN = ("nambu", "umeda")  # real patients used for training
REAL_TEST = ("celik", "fredjr")  # real patients held out as external tests (FRED Jr: its paper is a test study)
REAL_WEIGHT = 1.0
# v5: the Pipeline/Surpass cohort trains (both follow-ups); FRED Jr is the external flow-diverter test. The "ipd"
# split is still written and scored, but it is then in-sample and not a validation result.
IPD_TRAIN = False  # v5 set True: no gain on FRED Jr, and it removes the Pipeline/Surpass validation
# v7: patients from the whole open-access case-table harvest; Nambu moves out of training to stay a clean coiling
# retreatment test against the published coiling scores.
HARVEST = True
# v8: published-cohort recurrence effects (rupture, residual, diameter) for post-procedure coiling/SAC (prior.py)
PRIOR = True
# v10: pre-procedure published-effect twins for FD, SAC and intrasaccular devices (prior.pre_twins)
PRE_PRIOR = True
REAL_TRAIN = ("umeda",)
REAL_TEST = ("celik", "fredjr", "nambu")
# GPU arms (name, remote_train.py args): learn from observed cohort rates and real patients; the second arm keeps a
# light pull toward the meta-regression's per-patient spread.
# v1 also ran "group_aux" (--aux 0.3); it lost and was dropped. v2: real patients are ~3% of the loss at weight 1
# and ~23% at weight 10.
# v6 tried real weight 50 and 200 on v5 data: no gain. Selected model: v4 (this recipe, IPD_TRAIN False).
ARMS = tuple((f"s{k}", f"--loss group --aux 0 --real-weight 10 --seed {k}") for k in range(3))  # v3: averaged


def external_scores(recs: list[dict], cand: str) -> dict:
    """Patient-question scores per outcome and timing (end of procedure vs follow-up)."""
    out = {}
    for o in ("complete", "adequate"):
        for when, sel in (("immediate", lambda r: r["months"] == 0), ("followup", lambda r: r["months"] > 0)):
            rs = [r for r in recs if r["outcome"] == o and sel(r) and r.get(cand) is not None]
            if len(rs) >= 10 and 0 < sum(r["y"] for r in rs) < len(rs):
                out[f"{o}_{when}"] = patient_scores([r["y"] for r in rs], [r[cand] for r in rs])
    return out


def write_jsonl(path: Path, items: list[dict]) -> None:
    with open(path, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def eval_rows(rows: list[dict], split: str) -> list[dict]:
    """Held-out rows with an outcome, in the form the scorer needs."""
    out = []
    for i, r in enumerate(rows):
        if split_of(r["pmid"]) != split or r["n"] < 3:
            continue
        for outcome, field in (("complete", "complete_events"), ("adequate", "adequate_events")):
            if r.get(field) is not None:
                out.append({"row_index": i, "pmid": r["pmid"], "outcome": outcome, "modality": r["modality"],
                            "months": float(r["months_model"]), "y": int(min(r[field], r["n"])), "n": int(r["n"]),
                            "w": float(r["weight"])})
    return out


def meta_row_predictions(train_rows: list[dict], rows: list[dict], ev: list[dict]) -> dict:
    design = Design.build()
    imp = imputation_means(train_rows)
    preds = {}
    for outcome in ("complete", "adequate"):
        m = Model(design).fit(build_data(train_rows, outcome, imp, design))
        for e in ev:
            if e["outcome"] != outcome:
                continue
            r = rows[e["row_index"]]
            cov = {c: (r["cov"][c] if r["cov"].get(c) is not None else imp[r["family"]][c]) for c in r["cov"]}
            x = design.row(r["modality"], e["months"], e["months"] == 0, cov)
            preds[(e["row_index"], outcome)] = float(m.p_new_center(x[None, :])[0])
        preds[("model", outcome)] = m
    return preds


def fold_of(pmid: str, folds: int) -> int:
    return int(hashlib.sha1(f"fold:{pmid}".encode()).hexdigest(), 16) % folds


def merge_harvest(pts: list[dict]) -> tuple[list[dict], dict]:
    """Add verified patients from the Europe PMC/PMC case-table harvest (in-text and supplementary tables).

    One source per paper: where the original corpus and the harvest both admitted patients from the same PMID, the
    source with more admitted patients is kept (the harvest reads whole JATS tables; the original text was capped).
    Review-table rows and copied follow-up grades are removed from every source."""
    from .harvest import drop_copied_followups, drop_review_rows
    sources = {"corpus": pts}
    for name in ("patient_rows_harvest.json", "patient_rows_harvest_suppl.json",
                 "patient_rows_harvest_cases.json"):
        p = subdir("datasets") / name
        if p.exists():
            sources[name.split(".")[0]] = json.loads(p.read_text())["patients"]
    by: dict[str, dict[str, list[dict]]] = {}
    for s, ps in sources.items():
        ps, _ = drop_review_rows(ps)
        ps, _ = drop_copied_followups(ps)
        ps = [q for q in ({**p, "outcomes": [o for o in p["outcomes"] if o["months"] <= 120]} for p in ps)
              if q["outcomes"]]  # the model's horizon is 0-120 months
        for p in ps:
            by.setdefault(p["pmid"], {}).setdefault(s, []).append(p)
    out, used = [], {s: 0 for s in sources}
    for pmid, srcs in by.items():
        s = max(srcs, key=lambda k: (len(srcs[k]), k == "corpus"))
        used[s] += len(srcs[s])
        out += srcs[s]
    return out, {"patients": len(out), "papers": len(by), **used}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v0")
    ap.add_argument("--revision", required=True, help="pinned commit of the decider checkpoint")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=None,
                    help="patient cross-validation: hold out the case-table papers of this fold (of --folds) instead "
                         "of the val/test papers; every other paper's patients train")
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args(argv)
    root = subdir(f"decider/{a.version}")
    ddir = root / "data"
    ddir.mkdir(exist_ok=True)
    ds = json.loads((subdir("datasets") / "occlusion_rows.json").read_text())
    rows = ds["rows"]
    train_rows = [r for r in rows if split_of(r["pmid"]) == "train"]
    teachers = {o: Teacher.fit(train_rows, o) for o in ("complete", "adequate")}

    train = build_examples(rows, teachers, seed=a.seed, splits={"train"})
    val = build_examples(rows, teachers, seed=a.seed + 1, k_override=EVAL_K, splits={"val"})
    test = build_examples(rows, teachers, seed=a.seed + 2, k_override=EVAL_K, splits={"test"})
    ipd_path = subdir("ipd") / "fd_database.xlsx"
    ipd, ipd_excl = ipd_mod.load(ipd_path, with_demographics=True, study=IPD_STUDY)
    ipd_nd, _ = ipd_mod.load(ipd_path, with_demographics=False, study=IPD_STUDY)
    # real patients: training cohorts carry their own outcome as target; held-out cohorts are external tests
    opened = ipd_open.load(subdir("ipd") / "open-cohorts")
    real_train = []
    for src in REAL_TRAIN:
        for ex in opened[src]:
            ex.update(split="train", targets={k: float(o["y"]) for k, o in ex["obs"].items()},
                      weights={k: REAL_WEIGHT for k in ex["obs"]}, row_index={})
            real_train.append(ex)
    external = {src: opened[src] for src in REAL_TEST if src in opened}
    if "nambu" in REAL_TEST:  # retreatment endpoint, post-procedure state (published coiling scores' endpoint)
        external["nambu_retx"] = ipd_open.nambu_retreatment(ipd_open.sheet_rows(subdir("ipd") / "open-cohorts", "nambu"))
    if IPD_TRAIN:
        for p in ipd:
            fus = [(p["months"], p["occluded"])] + list(p.get("later") or [])
            ex = ipd_open._example("fdipd", p["id"], p["aneurysm"], {**IPD_STUDY, "pmid": "fd_ipd"},
                                   [("complete", "FD", m, y, p["device"]) for m, y in fus])
            ex.update(split="train", targets={k: float(o["y"]) for k, o in ex["obs"].items()},
                      weights={k: REAL_WEIGHT for k in ex["obs"]}, row_index={})
            real_train.append(ex)
    # verified patients from open full-text case tables: a paper's patients follow that paper's split, so patients
    # from validation and test papers are a held-out real-patient set
    pr_path = subdir("datasets") / "patient_rows.json"
    pts = json.loads(pr_path.read_text())["patients"] if pr_path.exists() else []
    pts, enrich_counts = patient_tables.merge_enrichment(pts)
    print(json.dumps({"enrichment_fields": enrich_counts}), flush=True)
    if HARVEST:
        pts, hv = merge_harvest(pts)
        print(json.dumps({"harvest": hv}), flush=True)
    papers = patient_tables.examples(pts, rows)

    def patient_train(pmid: str) -> bool:
        if a.fold is None:
            return split_of(pmid) == "train"
        return fold_of(pmid, a.folds) != a.fold
    for ex in papers:
        if patient_train(ex["pmid"]):
            ex.update(split="train", targets={k: float(o["y"]) for k, o in ex["obs"].items()},
                      weights={k: REAL_WEIGHT for k in ex["obs"]}, row_index={})
            real_train.append(ex)
    held = [ex for ex in papers if not patient_train(ex["pmid"])]
    if held:
        external["papers"] = held
    print(json.dumps({"real_train_by_source": {s: sum(e.get("source") == s for e in real_train)
                                               for s in sorted({e.get("source") for e in real_train})}}), flush=True)
    # post-procedure mode: patients with an end-of-procedure class and follow-up, the class as input
    post_train = []
    for ex in [ipd_open.post_procedure(e) for e in real_train]:
        if ex is not None:
            ex.update(split="train", targets={k: float(o["y"]) for k, o in ex["obs"].items()},
                      weights={k: REAL_WEIGHT for k in ex["obs"]}, row_index={})
            post_train.append(ex)
    real_train += post_train
    if PRIOR:
        from . import prior
        tw = prior.twins(post_train)
        if PRE_PRIOR:
            tw += prior.pre_twins(real_train)
        real_train += tw
        print(json.dumps({"prior_twins": len(tw)}), flush=True)
    for src in list(external):
        post = [x for x in (ipd_open.post_procedure(e) for e in external[src]) if x is not None]
        if post:
            external[f"{src}_post"] = post
    data_files = {"train": train + real_train, "val": val, "test": test, "ipd": ipd, "ipd_nodemo": ipd_nd, **external}
    for name, items in data_files.items():
        write_jsonl(ddir / f"{name}.jsonl", items)

    # ---- baselines on identical splits
    ev = {s: eval_rows(rows, s) for s in ("val", "test")}
    meta = meta_row_predictions(train_rows, rows, ev["val"] + ev["test"])
    hgb = tabular.fit(train + real_train, seed=a.seed)

    def hgb_rows(examples, evr):
        items, refs = [], []
        for ex in examples:
            for key, ri in ex["row_index"].items():
                items.append((ex["aneurysm"], key))
                refs.append((ri, key.split("|")[0]))
        acc: dict = {}
        for ref, p in zip(refs, tabular.predict_many(hgb, items), strict=True):
            acc.setdefault(ref, []).append(p)
        return {k: float(np.mean(v)) for k, v in acc.items()}

    hp = {**hgb_rows(val, ev["val"]), **hgb_rows(test, ev["test"])}
    for s in ("val", "test"):
        for e in ev[s]:
            e["pred_meta"] = meta[(e["row_index"], e["outcome"])]
            e["pred_hgb"] = hp.get((e["row_index"], e["outcome"]))
    (root / "eval_rows.json").write_text(json.dumps(ev))

    from ..model import FAMILY
    from ..predict import Predictor
    preds = {o: Predictor({"names": Design.build().names, "beta": meta[("model", o)].beta.tolist(),
                           "log_tau": meta[("model", o)].log_tau, "imputation_means": imputation_means(train_rows),
                           "family": FAMILY, "evidence": {}, "outcome": o}) for o in ("complete", "adequate")}
    pr = preds["complete"]

    def wide(an):
        neck, dome = an.get("neck_mm"), an.get("dome_mm")
        if neck is None:
            return None
        return neck >= 4 or (dome is not None and dome / neck < 2)

    y = [p["occluded"] for p in ipd]
    p_meta = [pr.predict("FD", p["months"], size_mm=p["aneurysm"]["size_mm"], ruptured=p["aneurysm"].get("ruptured"),
                         posterior=p["aneurysm"].get("circulation") == "posterior",
                         wide_neck=wide(p["aneurysm"]), bifurcation=p["aneurysm"].get("bifurcation", False),
                         bootstrap=False)["probability"] for p in ipd]
    p_hgb = tabular.predict_many(hgb, [(p["aneurysm"], next(iter(p["request"]["questions"]))) for p in ipd])

    # external real cohorts: every (patient, question) with an outcome, both baselines
    ext_scores, ext_preds = {}, {}
    for src, items in external.items():
        recs = []
        for ex in items:
            an = ex["aneurysm"]
            for k, o in ex["obs"].items():
                outcome, mod, months = tabular.parse_key(k)
                pm = preds[outcome].predict(mod, months, size_mm=an.get("size_mm"), ruptured=an.get("ruptured"),
                                            posterior=an.get("circulation") == "posterior" if an.get("circulation")
                                            else None, wide_neck=wide(an), bifurcation=an.get("bifurcation"),
                                            bootstrap=False)["probability"]
                recs.append({"id": ex["id"], "key": k, "outcome": outcome, "months": months, "y": o["y"],
                             "meta": float(pm), "item": (an, k)})
        for r, ph in zip(recs, tabular.predict_many(hgb, [r.pop("item") for r in recs]), strict=True):
            r["hgb"] = float(ph)
        ext_preds[src] = recs
        ext_scores[src] = {c: external_scores(recs, c) for c in ("meta", "hgb")}
    (root / "external_preds.json").write_text(json.dumps(ext_preds))
    base = {"splits": {"train_examples": len(train), "val_examples": len(val), "test_examples": len(test),
                       "train_real_patients": {**{s: len(opened[s]) for s in REAL_TRAIN},
                                               "papers": sum(ex["source"] == "papers" for ex in real_train)},
                       "external_patients": {s: len(v) for s, v in external.items()},
                       "train_studies": len({e["pmid"] for e in train}), "val_studies": len({e["pmid"] for e in val}),
                       "test_studies": len({e["pmid"] for e in test}), "ipd_patients": len(ipd),
                       "ipd_excluded": ipd_excl},
            "rows": {s: {c: {o: row_scores(*zip(*[(e["y"], e["n"], e["w"], e[f"pred_{c}"]) for e in ev[s]
                                                    if e["outcome"] == o and e.get(f"pred_{c}") is not None]))
                             for o in ("complete", "adequate")} for c in ("meta", "hgb")} for s in ("val", "test")},
            "ipd": {"meta": patient_scores(y, p_meta), "hgb": patient_scores(y, p_hgb)},
            "external": ext_scores}
    (root / "baselines.json").write_text(json.dumps(base, indent=1))

    # ---- GPU job directory
    job = root / "job"
    if job.exists():
        def gone_ok(func, path, exc):  # exFAT AppleDouble (._*) files disappear with their twins
            if not isinstance(exc, FileNotFoundError):
                raise exc
        shutil.rmtree(job, onexc=gone_ok)
    (job / "data").mkdir(parents=True)
    for name in data_files:
        shutil.copyfile(ddir / f"{name}.jsonl", job / "data" / f"{name}.jsonl")
    shutil.copyfile(Path(__file__).with_name("remote_train.py"), job / "remote_train.py")
    shutil.copyfile(Path(__file__).with_name("run.sh"), job / "run.sh")
    (job / "arms.txt").write_text("".join(f"{name} {args}\n" for name, args in ARMS))
    (job / "config.json").write_text(json.dumps({"model": MODEL, "revision": a.revision}, indent=1))
    files = sorted(p for p in root.rglob("*") if p.is_file() and not p.name.startswith("._"))
    manifest = {str(p.relative_to(root)): {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in files
                if p.name != "manifest.json"}
    manifest["_dataset_sha256_rows"] = ds["sha256_rows"]
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(base, indent=1)[:5000])


if __name__ == "__main__":
    main()
