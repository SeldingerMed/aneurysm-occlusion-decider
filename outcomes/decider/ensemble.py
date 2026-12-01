"""Mean-margin ensemble of seed runs: results/out-ens/logits_ft_<split>.jsonl with logits [0, mean margin].

    python -m outcomes.decider.ensemble --version v8 [--arms s0,s1,s2]
"""
from __future__ import annotations

import argparse
import json

from ..storage import subdir
from .score import margins


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--arms", default="s0,s1,s2")
    a = ap.parse_args(argv)
    res = subdir(f"decider/{a.version}") / "results"
    arms = a.arms.split(",")
    out = res / "out-ens"
    out.mkdir(exist_ok=True)
    (out / "env.json").write_bytes((res / f"out-{arms[0]}" / "env.json").read_bytes())
    for f in sorted((res / arms[0]).parent.glob(f"out-{arms[0]}/logits_ft_*.jsonl")):
        if f.name.startswith("._"):
            continue
        ms = [margins(res / f"out-{arm}" / f.name) for arm in arms]
        with open(out / f.name, "w") as fh:
            for i in ms[0]:
                keys = ms[0][i]
                fh.write(json.dumps({"id": i, "logits": {k: [0.0, sum(m[i][k] for m in ms) / len(ms)] for k in keys}})
                         + "\n")
        print(f.name, len(ms[0]))


if __name__ == "__main__":
    main()
