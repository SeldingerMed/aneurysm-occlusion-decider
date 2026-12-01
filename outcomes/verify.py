"""Validate extracted rows against their source abstracts and normalise them.

A row is admitted only if:
  * its quote is an exact (whitespace-normalised) substring of the abstract,
  * every count/percentage it reports is literally present in the abstract,
  * the event counts are consistent with n (and with the reported percentage when both are given).
Rows that fail are kept in a rejection log with the reason; nothing is silently repaired.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

MODALITIES = {"coil", "BAC", "SAC", "FD", "FD_coil", "WEB", "intrasaccular_other", "clip",
              "coiling_unspecified", "endovascular_mixed"}
TIMEPOINTS = {"immediate", "followup"}
RUPTURED = {"unruptured", "ruptured", "mixed", "unknown"}


def norm(s: str) -> str:
    s = s.replace("\u2009", " ").replace("\u00a0", " ").replace("\u2212", "-").replace("\u2013", "-")
    return re.sub(r"\s+", " ", s).strip().lower()


def _num_strings(x: float) -> list[str]:
    if x is None:
        return []
    if float(x).is_integer():
        i = int(x)
        return [str(i), f"{i}.0", f"{i}.00"]
    out = {f"{x}", f"{x:.1f}", f"{x:.2f}"}
    return [s.rstrip("0").rstrip(".") if "." in s else s for s in out] + list(out)


def number_in_text(x: float, text: str) -> bool:
    for s in _num_strings(x):
        if re.search(r"(?<![\d.])" + re.escape(s) + r"(?!\d|\.\d)", text):
            return True
    return False


@dataclass
class Verdict:
    ok: bool
    reasons: list[str] = field(default_factory=list)


def _n_implied(row: dict, n: int, text: str) -> bool:
    """n absent from the text is accepted when a literal count and literal percentage pin it down."""
    for k in ("complete", "adequate"):
        cnt, pct = row.get(f"{k}_n"), row.get(f"{k}_pct")
        if cnt and pct and number_in_text(cnt, text) and number_in_text(pct, text):
            decimals = len(str(float(pct)).split(".")[1].rstrip("0"))
            if abs(100 * cnt / n - pct) <= 10 ** (-decimals):  # allows rounding or truncation at stated precision
                return True
    return False


def _adequate_derived(row: dict, text: str) -> bool:
    """Adequate = complete + neck remnant, accepted when the remnant share is itself literal in the text."""
    cn, an, cp, ap = row.get("complete_n"), row.get("adequate_n"), row.get("complete_pct"), row.get("adequate_pct")
    ok = False
    if cn is not None and an is not None and an >= cn and number_in_text(cn, text):
        ok = number_in_text(an - cn, text)
    if cp is not None and ap is not None and ap >= cp and number_in_text(cp, text):
        diff = round(ap - cp, 1)
        ok = ok or number_in_text(diff, text) or number_in_text(round(diff), text) and abs(diff - round(diff)) < 0.05
    return ok


def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


NUMERIC_FIELDS = ("n", "complete_n", "complete_pct", "adequate_n", "adequate_pct", "months")


def check_row(row: dict, abstract: str) -> Verdict:
    """Admit or reject one extracted row. Malformed LLM output is rejected with reasons, never raised."""
    r: list[str] = []
    if not isinstance(row, dict):
        return Verdict(False, ["row_not_object"])
    bad = [f"bad_{k}" for k in NUMERIC_FIELDS if row.get(k) is not None and not _is_num(row.get(k))]
    if bad:
        return Verdict(False, bad)
    ab = norm(abstract)
    quote = row.get("quote")
    q = norm(quote) if isinstance(quote, str) else ""
    if not q or q not in ab:
        r.append("quote_not_in_abstract")
    if row.get("modality") not in MODALITIES:
        r.append("bad_modality")
    if row.get("timepoint") not in TIMEPOINTS:
        r.append("bad_timepoint")
    n = row.get("n")
    if n is None or n < 1 or not float(n).is_integer():
        r.append("bad_n")
        return Verdict(False, r)
    n = int(n)
    if not number_in_text(n, ab) and not _n_implied(row, n, ab):
        r.append("n_not_in_abstract")
    any_outcome = False
    for k in ("complete", "adequate"):
        cnt, pct = row.get(f"{k}_n"), row.get(f"{k}_pct")
        derived = k == "adequate" and _adequate_derived(row, ab)
        if cnt is not None:
            any_outcome = True
            if not float(cnt).is_integer() or cnt < 0 or cnt > n:
                r.append(f"{k}_n_out_of_range")
            elif not number_in_text(cnt, ab) and not derived:
                r.append(f"{k}_n_not_in_abstract")
        if pct is not None:
            any_outcome = True
            if not 0 <= pct <= 100:
                r.append(f"{k}_pct_out_of_range")
            elif not number_in_text(pct, ab) and not derived:
                r.append(f"{k}_pct_not_in_abstract")
        if cnt is not None and pct is not None and n > 0:
            # allow rounding and an off-by-denominator of one
            if abs(100 * cnt / n - pct) > max(1.5, 100 / n):
                r.append(f"{k}_count_pct_mismatch")
    if not any_outcome:
        r.append("no_outcome")
    if any_outcome and q:
        nums = [row.get(k) for k in ("complete_n", "complete_pct", "adequate_n", "adequate_pct")]
        if not any(x is not None and number_in_text(x, q) for x in nums):
            r.append("outcome_number_not_in_quote")
    m = row.get("months")
    if row.get("timepoint") == "immediate" and m not in (None, 0):
        r.append("immediate_with_months")
    if m is not None and (m < 0 or m > 240):
        r.append("months_out_of_range")
    if row.get("timepoint") == "followup" and m is not None and m < 0.5:
        r.append("followup_months_too_small")
    return Verdict(not r, r)


def events(row: dict, kind: str) -> int | None:
    """Event count, from the count or (if only a percentage) the rounded pct x n."""
    cnt, pct, n = row.get(f"{kind}_n"), row.get(f"{kind}_pct"), int(row["n"])
    if cnt is not None:
        return int(cnt)
    if pct is not None:
        return int(round(pct * n / 100))
    return None


def load_corpus(path: Path) -> dict[str, dict]:
    return {r["pmid"]: r for r in (json.loads(l) for l in open(path))}
