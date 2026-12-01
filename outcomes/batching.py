import re


def n_hint(abstract: str) -> int:
    """Largest '<N> aneurysms/patients' count in an abstract (ordering heuristic only)."""
    m = [int(x) for x in re.findall(
        r"(\d{2,5})\s+(?:consecutive\s+|unruptured\s+|ruptured\s+|intracranial\s+|treated\s+|patients with\s+)*"
        r"(?:aneurysms|patients)", abstract or "")]
    return max(m) if m else 0
