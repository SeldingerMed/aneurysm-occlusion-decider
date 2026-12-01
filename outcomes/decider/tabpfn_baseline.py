"""TabPFN baseline on the same training data and evaluation sets as the decider, scored by the same code.

    python -m outcomes.decider.tabpfn_baseline prep --version v2
    python -m outcomes.decider.tabpfn_baseline run  --version v2 --sid s-...
    python -m outcomes.decider.tabpfn_baseline emit --version v2
    python -m outcomes.decider.score --version v2 --arm tabpfn

prep: tabular features (the gradient-boosting feature set) for every training (patient, question) and every
evaluation question. TabPFN takes hard labels and a bounded context, so a synthetic patient's label is drawn from
its cohort's observed rate (the quantity the decider's group loss fits; no meta-regression labels) and synthetic
rows are subsampled by their training weight; every real patient is kept with its own outcome.
run: uploads the arrays, fits TabPFN on the GPU box in a separate venv and fetches the predictions (TabPFN weights
stay on the box). emit: writes results/out-tabpfn/logits_ft_<split>.jsonl in the decider's format, so
`score --arm tabpfn` applies the same validation temperature and metrics.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np

from ..storage import subdir
from .score import read_jsonl
from .tabular import features, parse_key

CONTEXT = 10_000
REMOTE = """
import numpy as np, time, json
from tabpfn import TabPFNClassifier
d = np.load("tabpfn.npz")
keep = ~np.all(np.isnan(d["Xtr"]), axis=0)
t = time.time()
clf = TabPFNClassifier(device="cuda", random_state=0, ignore_pretraining_limits=True)
clf.fit(d["Xtr"][:, keep], d["ytr"])
X = d["Xev"][:, keep]
P = np.concatenate([clf.predict_proba(X[i:i + 4000])[:, 1] for i in range(0, len(X), 4000)])
np.save("tabpfn_pred.npy", P.astype("float64"))
print(json.dumps({"fit_predict_sec": round(time.time() - t, 1), "n_eval": int(len(P)), "kept_cols": int(keep.sum())}))
"""


def training_rows(train: list[dict], seed: int = 0, context: int = CONTEXT):
    rng = np.random.default_rng(seed)
    real, syn, syn_w = [], [], []
    for ex in train:
        for k, o in ex["obs"].items():
            f = features(ex["aneurysm"], *parse_key(k))
            if ex.get("cohort"):
                rate = (o["y"] + 0.5) / (o["n"] + 1.0)
                syn.append((f, rate))
                syn_w.append(ex["weights"][k])
            else:
                real.append((f, int(o["y"])))
    m = max(0, min(len(syn), context - len(real)))
    pick = rng.choice(len(syn), size=m, replace=False, p=np.asarray(syn_w) / np.sum(syn_w))
    X = [f for f, _ in real] + [syn[i][0] for i in pick]
    y = [v for _, v in real] + [int(rng.random() < syn[i][1]) for i in pick]
    return np.array(X, float), np.array(y, int), {"real": len(real), "synthetic": int(m)}


def eval_rows(data: dict[str, list[dict]]):
    X, index = [], []
    for split, items in data.items():
        for ex in items:
            for k in ex["request"]["questions"]:
                X.append(features(ex["aneurysm"], *parse_key(k)))
                index.append((split, ex["id"], k))
    return np.array(X, float), index


def prep(root: Path) -> dict:
    ddir = root / "data"
    train = read_jsonl(ddir / "train.jsonl")
    Xtr, ytr, counts = training_rows(train)
    splits = sorted(p.stem for p in ddir.glob("*.jsonl") if p.stem != "train" and not p.name.startswith("._"))
    data = {s: read_jsonl(ddir / f"{s}.jsonl") for s in splits}
    Xev, index = eval_rows(data)
    out = root / "tabpfn"
    out.mkdir(exist_ok=True)
    buf = io.BytesIO()
    np.savez_compressed(buf, Xtr=Xtr, ytr=ytr, Xev=Xev)
    (out / "tabpfn.npz").write_bytes(buf.getvalue())
    (out / "index.json").write_text(json.dumps(index))
    info = {**counts, "positives": float(ytr.mean()), "eval": len(index),
            "sha256": hashlib.sha256(buf.getvalue()).hexdigest()}
    (out / "prep.json").write_text(json.dumps(info, indent=1))
    return info


def run(root: Path, sid: str) -> dict:
    from .fetch import fetch
    from .launch import sh
    out = root / "tabpfn"
    blob = (out / "tabpfn.npz").read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    b64 = base64.b64encode(blob).decode()
    w = "/workspace/tabpfn"
    sh(sid, f"mkdir -p {w} && rm -f {w}/in.b64.*")
    for i in range(0, len(b64), 90_000):
        r = sh(sid, f"printf %s '{b64[i:i + 90_000]}' > {w}/in.b64.{i // 90_000:04d}")
        if r.get("returncode") != 0:
            raise SystemExit(f"upload failed: {r.get('stderr', '')[-300:]}")
    script = base64.b64encode(REMOTE.encode()).decode()
    r = sh(sid, f"cd {w} && cat in.b64.* | base64 -d > tabpfn.npz && echo '{digest}  tabpfn.npz' | sha256sum -c - && "
                f"echo {script} | base64 -d > fit.py")
    if r.get("returncode") != 0:
        raise SystemExit(f"integrity check failed: {r.get('stdout', '')[-300:]} {r.get('stderr', '')[-300:]}")
    setup = (f"cd {w} && ( [ -x venv/bin/python ] || python3 -m venv --system-site-packages venv ) && "
             f"venv/bin/pip install -q 'tabpfn==2.0.9' > pip.log 2>&1 && venv/bin/python fit.py > fit.log 2>&1; "
             f"echo rc=$? >> fit.log")
    import time
    from .launch import cli
    sh(sid, f"rm -f {w}/fit.log {w}/tabpfn_pred.npy")
    cli(["spawn", "--on", sid, "sh", "-c", setup])
    log = ""
    for _ in range(90):  # up to ~45 min
        time.sleep(30)
        log = sh(sid, f"tail -c 1500 {w}/fit.log 2>/dev/null; echo; tail -c 600 {w}/pip.log 2>/dev/null").get("stdout", "")
        if "rc=" in log:
            break
    if "rc=0" not in log:
        raise SystemExit(f"tabpfn failed:\n{log}")
    fetch(sid, f"{w}/tabpfn_pred.npy", out / "tabpfn_pred.npy")
    return {"log": log.strip().splitlines()[-2:]}


def emit(root: Path) -> dict:
    out = root / "tabpfn"
    index = json.loads((out / "index.json").read_text())
    P = np.load(out / "tabpfn_pred.npy")
    assert len(P) == len(index)
    res = root / "results" / "out-tabpfn"
    res.mkdir(parents=True, exist_ok=True)
    by: dict[str, dict[str, dict[str, list[float]]]] = {}
    for (split, i, k), p in zip(index, P, strict=True):
        p = min(max(float(p), 1e-5), 1 - 1e-5)
        by.setdefault(split, {}).setdefault(i, {})[k] = [0.0, math.log(p / (1 - p))]
    for split, rows in by.items():
        with open(res / f"logits_ft_{split}.jsonl", "w") as f:
            for i, lg in rows.items():
                f.write(json.dumps({"id": i, "logits": lg}) + "\n")
    (res / "env.json").write_text(json.dumps({"temperature0": 1.0, "model": "TabPFN v2 (tabpfn 2.0.9)"}))
    return {s: len(r) for s, r in by.items()}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("prep", "run", "emit"))
    ap.add_argument("--version", required=True)
    ap.add_argument("--sid")
    a = ap.parse_args(argv)
    root = subdir(f"decider/{a.version}")
    fn = {"prep": lambda: prep(root), "run": lambda: run(root, a.sid), "emit": lambda: emit(root)}[a.cmd]
    print(json.dumps(fn(), indent=1))


if __name__ == "__main__":
    main()
