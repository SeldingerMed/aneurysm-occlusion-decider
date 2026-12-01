"""Decision-model interface: aneurysm case state and typed questions (pplx-decider request schema).

The state is a short, fixed-order description of one aneurysm. A field that is not known is left out rather than
guessed, so "not stated" means "not known" both in training and in use. Numbers are written with their unit and a
clinical band, because decision models read numbers as text.

Questions are `noul` (probability of a yes/no proposition): complete or adequate occlusion on the angiogram at a
given time after a given treatment. One state can carry questions for several treatments, which is how the
planner compares options.
"""
from __future__ import annotations

import math
from typing import Any

MODALITY_TEXT = {
    "coil": "unassisted endovascular coiling",
    "BAC": "balloon-assisted coiling",
    "SAC": "stent-assisted coiling",
    "coiling_unspecified": "endovascular coiling",
    "FD": "flow diverter",
    "FD_coil": "flow diverter with adjunctive coiling",
    "WEB": "WEB intrasaccular flow disruptor",
    "intrasaccular_other": "intrasaccular flow disruptor",
    "clip": "microsurgical clipping",
}
OUTCOME_TEXT = {
    "complete": ("complete occlusion (Raymond-Roy class 1 or O'Kelly-Marotta grade D: no contrast filling of "
                 "the aneurysm or its neck)"),
    "adequate": ("adequate occlusion (complete occlusion or a residual neck only: Raymond-Roy class 1-2, "
                 "O'Kelly-Marotta C3-D)"),
}
OUTCOME_CRITERIA = {
    "complete": {"true": "Complete occlusion", "false": "Any residual filling (neck remnant or aneurysm remnant)"},
    "adequate": {"true": "Complete occlusion or neck remnant only", "false": "Residual aneurysm filling"},
}


def size_band(mm: float) -> str:
    if mm < 3:
        return "very small, <3 mm"
    if mm < 7:
        return "small, 3-6.9 mm"
    if mm < 10:
        return "medium, 7-9.9 mm"
    if mm < 25:
        return "large, 10-24.9 mm"
    return "giant, >=25 mm"


def _fmt(x: float) -> str:
    return f"{x:.1f}".rstrip("0").rstrip(".") if abs(x - round(x)) > 1e-9 else str(int(round(x)))


IMMEDIATE_TEXT = {1: "complete occlusion (Raymond-Roy class 1)", 2: "neck remnant (Raymond-Roy class 2)",
                  3: "residual aneurysm filling (Raymond-Roy class 3)"}


def aneurysm_state(a: dict[str, Any]) -> str:
    """Render one aneurysm. Recognised keys (all optional): size_mm, size_range_mm (lo, hi), dome_mm, neck_mm,
    wide_neck, ruptured, location, circulation ('anterior'|'posterior'), bifurcation, age, sex,
    shape ('saccular'|'fusiform'), branch_involved, prior_treatment, smoker, hypertension,
    immediate_class (1|2|3: end-of-procedure Raymond-Roy class, post-procedure mode) with packing_density_pct and
    device_count (procedural, rendered only in post-procedure mode), notes (list)."""
    lines = ["Intracranial aneurysm referred for treatment."]
    loc = a.get("location")
    where = []
    if a.get("circulation") in ("anterior", "posterior"):
        where.append(f"{a['circulation']} circulation")
    if a.get("bifurcation") is True:
        where.append("bifurcation aneurysm")
    elif a.get("bifurcation") is False:
        where.append("sidewall aneurysm")
    if loc or where:
        lines.append("Location: " + (loc or "not further specified") + (f" ({', '.join(where)})" if where else ""))
    if a.get("ruptured") is True:
        lines.append("Rupture status: ruptured (presented with subarachnoid haemorrhage)")
    elif a.get("ruptured") is False:
        lines.append("Rupture status: unruptured")
    s = a.get("size_mm")
    if s is not None:
        lines.append(f"Maximum diameter: {_fmt(s)} mm ({size_band(s)})")
    elif a.get("size_range_mm"):
        lo, hi = a["size_range_mm"]
        lines.append(f"Maximum diameter: between {_fmt(lo)} and {_fmt(hi)} mm")
    dome, neck = a.get("dome_mm"), a.get("neck_mm")
    if dome is not None:
        lines.append(f"Dome height: {_fmt(dome)} mm")
    if neck is not None:
        wide = neck >= 4 or (dome is not None and dome / neck < 2)
        lines.append(f"Neck width: {_fmt(neck)} mm ({'wide neck' if wide else 'narrow neck'})")
        if dome is not None and neck > 0:
            r = dome / neck
            lines.append(f"Dome-to-neck ratio: {r:.2f} ({'<2, unfavourable for coiling' if r < 2 else '>=2'})")
    elif a.get("wide_neck") is True:
        lines.append("Neck: wide (>=4 mm or dome-to-neck ratio <2)")
    elif a.get("wide_neck") is False:
        lines.append("Neck: narrow (<4 mm and dome-to-neck ratio >=2)")
    if a.get("shape") in ("fusiform", "saccular"):
        lines.append(f"Morphology: {a['shape']}")
    if a.get("branch_involved") is True:
        lines.append("Branch involvement: a branch artery arises from the aneurysm sac or neck")
    elif a.get("branch_involved") is False:
        lines.append("Branch involvement: none")
    if a.get("prior_treatment") is True:
        lines.append("Treatment history: previously treated aneurysm (recurrence or retreatment)")
    if a.get("age") is not None:
        lines.append(f"Patient age: {int(a['age'])} years")
    if a.get("sex") in ("female", "male"):
        lines.append(f"Patient sex: {a['sex']}")
    risk = [t for k, t in (("smoker", "smoker"), ("hypertension", "hypertension")) if a.get(k) is True]
    norisk = [t for k, t in (("smoker", "non-smoker"), ("hypertension", "no hypertension")) if a.get(k) is False]
    if risk or norisk:
        lines.append("Risk factors: " + ", ".join(risk + norisk))
    if a.get("immediate_class") in IMMEDIATE_TEXT:
        lines.append("End-of-procedure angiogram: " + IMMEDIATE_TEXT[a["immediate_class"]])
        if a.get("packing_density_pct") is not None:
            lines.append(f"Coil packing density: {_fmt(a['packing_density_pct'])}%")
        if a.get("device_count") is not None:
            lines.append(f"Devices implanted: {int(a['device_count'])}")
    for note in a.get("notes") or []:
        lines.append(str(note))
    return "\n".join(lines)


DESIGN_TEXT = {"rct": "randomised controlled trial", "prospective": "prospective study", "registry": "registry",
               "retrospective": "retrospective series"}
SCALE_TEXT = {"RR": "Raymond-Roy scale", "OKM": "O'Kelly-Marotta scale", "WOS": "WEB occlusion scale"}
# What a prediction for a new patient should assume: outcomes graded the way the best current studies grade them.
REFERENCE_STUDY = {"design": "prospective", "multicenter": True, "year": 2025, "scale": "RR"}


def study_text(s: dict[str, Any] | None) -> str:
    """How the outcome is observed: design, centres, era and occlusion scale. Unknown parts are left out."""
    if not s:
        return ""
    parts = []
    design = str(s.get("design") or "").lower()
    multi = True if design == "multicenter" else s.get("multicenter")
    d = DESIGN_TEXT.get(design)
    if d:
        parts.append(("multicentre " if multi is True else "single-centre " if multi is False else "") + d)
    elif multi is not None:
        parts.append("multicentre study" if multi else "single-centre study")
    if s.get("year"):
        parts.append(f"published {int(s['year'])}")
    sc = SCALE_TEXT.get(str(s.get("scale") or ""))
    if sc:
        parts.append(f"occlusion graded on the {sc}")
    return ("Outcome assessment: " + "; ".join(parts)) if parts else ""


def full_state(a: dict[str, Any], study: dict[str, Any] | None = None) -> str:
    st = study_text(study)
    return aneurysm_state(a) + (("\n" + st) if st else "")


def timepoint_text(months: float) -> str:
    if months <= 0:
        return "on the final angiogram at the end of the procedure"
    return f"on follow-up angiography {_fmt(months)} months after treatment"


def question_key(outcome: str, modality: str, months: float) -> str:
    return f"{outcome}|{modality}|{_fmt(months)}"


def occlusion_question(outcome: str, modality: str, months: float, device: str | None = None) -> dict[str, Any]:
    if outcome not in OUTCOME_TEXT:
        raise ValueError(f"unknown outcome {outcome!r}")
    if modality not in MODALITY_TEXT:
        raise ValueError(f"unknown modality {modality!r}")
    if months is None or not 0 <= months <= 240 or math.isnan(months):
        raise ValueError("months must be between 0 and 240")
    treat = MODALITY_TEXT[modality] + (f" (device: {device})" if device else "")
    return {
        "type": "noul",
        "instructions": (f"Treatment: {treat}. Will this aneurysm show {OUTCOME_TEXT[outcome]} "
                         f"{timepoint_text(months)}?"),
        "criteria": dict(OUTCOME_CRITERIA[outcome]),
    }


def request(aneurysm: dict[str, Any], asks: list[tuple[str, str, float, str | None]],
            study: dict[str, Any] | None = None) -> dict[str, Any]:
    """A decider request: one aneurysm, one question per (outcome, modality, months, device).

    `study` describes how the outcome would be observed; pass REFERENCE_STUDY for a planning prediction."""
    qs = {}
    for outcome, modality, months, device in asks:
        qs[question_key(outcome, modality, months)] = occlusion_question(outcome, modality, months, device)
    if not qs:
        raise ValueError("at least one question is required")
    return {"state": full_state(aneurysm, study), "questions": qs}
