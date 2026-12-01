"""Download the open patient-level cohorts used for training and external testing, and verify their hashes.

    OUTCOMES_DATA_ROOT=... python -m outcomes.decider.fetch_open

Writes to <data>/ipd/open-cohorts/ (the files ipd_open.FILES names) and <data>/ipd/fd_database.xlsx. All CC BY 4.0.
A file whose SHA-256 differs from the one evaluated in the paper is refused.
"""
from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

from ..storage import subdir

SOURCES = [
    {"file": "open-cohorts/nambu2022_pone.0261996.s001.xlsx", "role": "external test (coiling)",
     "citation": "Nambu I, et al. PLoS One 2022;17:e0261996", "doi": "10.1371/journal.pone.0261996",
     "url": "https://journals.plos.org/plosone/article/file?type=supplementary&id=info:doi/10.1371/journal.pone.0261996.s001",
     "sha256": "e328d015a334edeb26a7cc7fb974005e914b4405e847fcf7b080cb63ccf88d1c"},
    {"file": "open-cohorts/kocer2021_fneur.2021.722183_Data_Sheet_1.docx", "role": "external test (flow diversion)",
     "citation": "Jesser J, et al. Front Neurol 2021;12:722183", "doi": "10.3389/fneur.2021.722183",
     "url": "https://www.frontiersin.org/api/v4/articles/722183/file/Data_Sheet_1.docx/"
            "722183_supplementary-materials_datasheets_1_docx/1",
     "sha256": "5cb0c8ee0f38340cd15cc7f376dc2c0d88b20945e3b74df244b8b17f7885b6da"},
    {"file": "fd_database.xlsx", "role": "external test (flow diversion)",
     "citation": "Feigen C. Mendeley Data 2022", "doi": "10.17632/nzzx92ky6r.2",
     "url": "https://data.mendeley.com/public-files/datasets/nzzx92ky6r/files/052b6ce5-9a91-4f53-beda-8aae41fd215c/"
            "file_downloaded",
     "sha256": "52647b0d8cf41c0c1e6391a8566bb53e671b79b2e8100fdb5704390cf55b4330"},
    {"file": "open-cohorts/celik2022_s41598-022-15113-w_MOESM1.xlsx", "role": "external test (intrasaccular, basilar)",
     "citation": "Celik E, et al. Sci Rep 2022;12:10899", "doi": "10.1038/s41598-022-15113-w",
     "url": "https://static-content.springer.com/esm/art%3A10.1038%2Fs41598-022-15113-w/MediaObjects/"
            "41598_2022_15113_MOESM1_ESM.xlsx",
     "sha256": "76deca1425ade6d4eba458d59103688e8f6b043a3575bc50b9b6f70cdfd80d64"},
    {"file": "open-cohorts/umeda2017_pone.0190222.s001.xlsx", "role": "training (coiling patients)",
     "citation": "Umeda Y, et al. PLoS One 2017;12:e0190222", "doi": "10.1371/journal.pone.0190222",
     "url": "https://journals.plos.org/plosone/article/file?type=supplementary&id=info:doi/10.1371/journal.pone.0190222.s001",
     "sha256": "e5f3f5b3c3b9b0cbcbea840396ef1d6a7dbf41dc67f314140d015f23979d4a82"},
]


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fetch(src: dict, root: Path, timeout: int = 120) -> dict:
    dest = root / src["file"]
    if dest.exists() and sha256(dest.read_bytes()) == src["sha256"]:
        return {"file": src["file"], "status": "present"}
    req = urllib.request.Request(src["url"], headers={"User-Agent": "Mozilla/5.0 (aneurysm-occlusion-decider)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        blob = r.read()
    got = sha256(blob)
    if got != src["sha256"]:
        raise SystemExit(f"{src['file']}: sha256 {got} does not match the evaluated file {src['sha256']}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(blob)
    return {"file": src["file"], "status": "downloaded", "bytes": len(blob)}


def main() -> None:
    root = subdir("ipd")
    for src in SOURCES:
        print(json.dumps(fetch(src, root)), flush=True)


if __name__ == "__main__":
    main()
