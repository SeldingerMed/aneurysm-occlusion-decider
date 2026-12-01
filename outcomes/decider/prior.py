"""Published-cohort knowledge for post-procedure recurrence after coiling and stent-assisted coiling.

Published case series (the bulk of the harvested patients) are a selected population: in them rupture carries no
signal for follow-up occlusion, while multivariable analyses of consecutive clinical cohorts find ruptured
aneurysms, a residual at the end of the procedure and larger diameter recur more. The decider learns those effects
from knowledge examples: every post-procedure coiling/SAC training patient gets a twin per rupture status and end-of-procedure Raymond-Roy class whose soft
targets come from the published effects, anchored to that patient's observed outcome scale.

Effects (log scale, geometric mean of the two verified multivariable cohort estimates; Nambu 2022 and the
basilar-tip cohort are not sources):
  rupture          He 2023 (PMID 38033770) HR 7.782; Hendricks/Kwon cohort (PMID 32613253, 267 aneurysms) OR 1.656
  RR II/III vs I   He 2023 HR 2.852; PMID 32613253 OR 1.747
  diameter per mm  He 2023 HR 1.221; PMID 32613253 OR 1.145
"""
from __future__ import annotations

import math

from scipy.special import expit, logit

from .state import full_state

RUPTURE = math.log(math.sqrt(7.782 * 1.656))
RESIDUAL = math.log(math.sqrt(2.852 * 1.747))
PER_MM = math.log(math.sqrt(1.221 * 1.145))
WEIGHT = 3.0  # real patients weigh 10
DEVICES = ("coil", "SAC", "BAC")
CLASSES = (1, 2, 3)
GRID = True  # v9: twins over rupture x end-of-procedure class (v8: rupture only, 438 twins)


# ---- v10: pre-procedure knowledge twins (no end-of-procedure grade in the state)
# Log-odds of INCOMPLETE occlusion. Sources are verified multivariable estimates (exact quotes in
# docs/multivariable_effects.json); held-out test cohorts are not sources.
#   FD   age >70        OR 2.0 [1.1, 3.8], 380 aneurysms (PMID 28912285)
#   FD   branch         geometric mean of aOR 11.68 (PMID 34716215) and aOR 3.81 (PMID 42498627)
#   SAC  rupture/size   as above (He 2023; PMID 32613253)
#   SAC  posterior      OR 2.29 [1.21, 4.32], 283 aneurysms (PMID 25727039)
#   IA   former smoker  OR 0.5 for complete -> 2.0; diameter OR 0.8/mm for complete; wall branch OR 0.4 -> 2.5
#                       (763 WEB aneurysms, PMID 38977286)
FD_AGE70 = math.log(2.0)
FD_BRANCH = math.log(math.sqrt(11.68 * 3.81))
SAC_POSTERIOR = math.log(2.29)
IA_SMOKER = math.log(2.0)
IA_PER_MM = math.log(1 / 0.8)
IA_BRANCH = math.log(2.5)
PRE_GRIDS = {
    "FD": [{"age": age, "branch_involved": br} for age in (58, 75) for br in (False, True)],
    "SAC": [{"ruptured": rup, "circulation": c} for rup in (False, True) for c in ("anterior", "posterior")],
    "intrasaccular_other": [{"smoker": s, "branch_involved": br} for s in (False, True) for br in (False, True)],
}
PRE_FAMILY = {"FD": "FD", "FD_coil": "FD", "SAC": "SAC", "intrasaccular_other": "intrasaccular_other",
              "WEB": "intrasaccular_other"}
# prevalence used to centre each effect so the twin grid averages to the observed population rate
PREVALENCE = {"age70": 0.25, "branch": 0.25, "ruptured": 0.3, "posterior": 0.15, "smoker": 0.3}


def incomplete_logit_pre(family: str, a: dict) -> float:
    """Centred log-odds of incomplete occlusion for a pre-procedure state in one device family."""
    size = min(a.get("size_mm") or 7.0, 25.0)
    if family == "FD":
        return (FD_AGE70 * (((a.get("age") or 0) > 70) - PREVALENCE["age70"])
                + FD_BRANCH * (bool(a.get("branch_involved")) - PREVALENCE["branch"]))
    if family == "SAC":
        return (RUPTURE * (bool(a.get("ruptured")) - PREVALENCE["ruptured"])
                + SAC_POSTERIOR * ((a.get("circulation") == "posterior") - PREVALENCE["posterior"])
                + PER_MM * (size - 7.0))
    return (IA_SMOKER * (bool(a.get("smoker")) - PREVALENCE["smoker"])
            + IA_BRANCH * (bool(a.get("branch_involved")) - PREVALENCE["branch"])
            + IA_PER_MM * (size - 7.0))


def pre_twins(train_examples: list[dict]) -> list[dict]:
    """Pre-procedure twins of real FD/SAC/intrasaccular training patients with published-effect soft targets.

    The anchor for each question key (outcome|device|month) is the observed occlusion rate of the real
    pre-procedure training patients for that key (pooled over months within outcome|device when sparse)."""
    pre = [ex for ex in train_examples if ex.get("source") not in ("prior", None)
           and ex["aneurysm"].get("immediate_class") is None]
    rates: dict[str, list[float]] = {}
    for ex in pre:
        for k, o in ex["obs"].items():
            rates.setdefault(k, []).append(o["y"])
            rates.setdefault("|".join(k.split("|")[:2]), []).append(o["y"])

    def base(k: str) -> float:
        ys = rates.get(k) if len(rates.get(k, [])) >= 20 else rates.get("|".join(k.split("|")[:2]), [])
        return min(max(sum(ys) / len(ys), 0.05), 0.97) if ys else 0.7

    out = []
    for ex in pre:
        qs = {k: q for k, q in ex["request"]["questions"].items() if k.split("|")[1] in PRE_FAMILY}
        if not qs:
            continue
        fam = PRE_FAMILY[next(iter(qs)).split("|")[1]]
        for i, change in enumerate(PRE_GRIDS[fam]):
            a = {**ex["aneurysm"], **change}
            off = incomplete_logit_pre(fam, a)
            targets = {k: float(expit(logit(base(k)) - off)) for k in qs}
            out.append({"id": f"{ex['id']}|preprior|{i}", "pmid": ex["pmid"], "source": "prior",
                        "split": "train", "aneurysm": a, "study": ex["study"],
                        "request": {"state": full_state(a, ex["study"]), "questions": qs},
                        "obs": {k: {"y": t, "n": 1, "w": 1.0} for k, t in targets.items()},
                        "targets": targets, "weights": {k: WEIGHT for k in qs}, "row_index": {}})
    return out


def recurrence_logit(a: dict) -> float:
    """Log-odds of recurrence relative to an unruptured 7 mm aneurysm completely occluded at the end of procedure."""
    size = a.get("size_mm") or 7.0
    return (RUPTURE * bool(a.get("ruptured")) + RESIDUAL * ((a.get("immediate_class") or 1) >= 2)
            + PER_MM * (min(size, 25.0) - 7.0))


def twins(post_examples: list[dict]) -> list[dict]:
    """Rupture-status twins of post-procedure coiling/SAC patients with published-effect soft targets.

    For each follow-up question the patient's own observed occlusion rate in its paper's population is replaced by
    a probability: the reference occlusion probability of the training population (base) moved by the published
    recurrence log-odds for the twin's rupture status, residual and diameter."""
    keys = [k for ex in post_examples for k in ex["obs"] if k.split("|")[1] in DEVICES]
    base = {}
    for outcome in ("complete", "adequate"):
        ys = [ex["obs"][k]["y"] for ex in post_examples for k in ex["obs"]
              if k in keys and k.startswith(outcome + "|") and ex["aneurysm"].get("immediate_class") == 1
              and not ex["aneurysm"].get("ruptured")]
        base[outcome] = min(max(sum(ys) / len(ys), 0.05), 0.97) if ys else 0.85
    out = []
    for ex in post_examples:
        qs = {k: q for k, q in ex["request"]["questions"].items() if k.split("|")[1] in DEVICES}
        if not qs or ex["aneurysm"].get("ruptured") is None:
            continue
        grid = [(rup, c) for rup in (False, True) for c in CLASSES] if GRID else \
            [(rup, ex["aneurysm"].get("immediate_class")) for rup in (False, True)]
        for rup, cls in grid:
            a = {**ex["aneurysm"], "ruptured": rup, "immediate_class": cls}
            targets = {k: float(expit(logit(base[k.split("|")[0]]) - recurrence_logit(a))) for k in qs}
            out.append({"id": f"{ex['id']}|prior|{'r' if rup else 'u'}{cls}", "pmid": ex["pmid"], "source": "prior",
                        "split": "train", "aneurysm": a, "study": ex["study"],
                        "request": {"state": full_state(a, ex["study"]), "questions": qs},
                        "obs": {k: {"y": t, "n": 1, "w": 1.0} for k, t in targets.items()},
                        "targets": targets, "weights": {k: WEIGHT for k in qs}, "row_index": {}})
    return out
