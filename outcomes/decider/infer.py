"""Occlusion probabilities from the released aneurysm decision model.

    pip install -e ".[infer]"
    python -m outcomes.decider.infer case.json [--device cuda|mps|cpu] [--weights DIR]

case.json describes one aneurysm; every field is optional and anything unknown is simply left out:

    {"aneurysm": {"size_mm": 7.2, "neck_mm": 3.5, "location": "basilar apex", "circulation": "posterior",
                  "ruptured": false, "age": 61, "sex": "female"},
     "procedures": ["coil", "WEB", "FD"],
     "months": 12}

Post-treatment predictions add "immediate_class" (Raymond-Roy 1-3 on the final angiogram) to the aneurysm.
Procedures use the model's codes: coil, BAC, SAC, coiling_unspecified, FD, FD_coil, WEB, intrasaccular_other.

The release holds two components on one base model. Coiling questions go to the coiling component and every other
procedure to the second; each component is a mean-margin ensemble of three LoRA seeds with its own temperature:
p = sigmoid(mean over seeds of (logit_true - logit_false) / T), exactly as the evaluation pipeline scored them.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

from .state import MODALITY_TEXT, REFERENCE_STUDY, request

MODEL_REPO = "seldingermed/aneurysm-occlusion-decider"
COILING = frozenset({"coil", "BAC", "coiling_unspecified"})
COMPONENTS = ("coiling", "other")
DEFAULT_PROCEDURES = ("coil", "WEB", "FD")
OUTCOMES = ("complete", "adequate")


def component(procedure: str) -> str:
    if procedure not in MODALITY_TEXT or procedure == "clip":
        raise ValueError(f"unknown procedure {procedure!r}; use one of "
                         f"{sorted(k for k in MODALITY_TEXT if k != 'clip')}")
    return "coiling" if procedure in COILING else "other"


def combine(seed_logits: list[dict[str, list[float]]], temperature: float) -> dict[str, float]:
    """Mean-margin ensemble of per-seed [false, true] logits, then temperature and logistic."""
    keys = set(seed_logits[0])
    if any(set(s) != keys for s in seed_logits):
        raise ValueError("every seed must answer the same questions")
    out = {}
    for k in sorted(keys):
        m = sum(float(s[k][1]) - float(s[k][0]) for s in seed_logits) / len(seed_logits)
        out[k] = 1.0 / (1.0 + math.exp(-m / temperature))
    return out


def build_requests(case: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """One decider request per component, each holding that component's questions."""
    a = case.get("aneurysm") or {}
    months = float(case.get("months", 12))
    devices = case.get("devices") or {}
    study = case.get("study") or REFERENCE_STUDY
    asks: dict[str, list] = {}
    for proc in case.get("procedures") or DEFAULT_PROCEDURES:
        for outcome in OUTCOMES:
            asks.setdefault(component(proc), []).append((outcome, proc, months, devices.get(proc)))
    return {c: request(a, q, study) for c, q in asks.items()}


def read_manifest(weights: Path) -> dict[str, Any]:
    man = json.loads((Path(weights) / "release.json").read_text())
    if set(man.get("components", {})) != set(COMPONENTS):
        raise ValueError(f"release.json components must be {COMPONENTS}")
    for c in COMPONENTS:
        comp = man["components"][c]
        if not comp.get("seeds") or not comp.get("temperature"):
            raise ValueError(f"component {c} needs seeds and a temperature")
    return man


class OcclusionDecider:
    """Loads the base decision model once and swaps the LoRA seeds of each component in and out."""

    def __init__(self, weights: Path | None = None, device: str | None = None):
        import torch
        from huggingface_hub import snapshot_download

        self.torch = torch
        self.weights = Path(weights) if weights else Path(snapshot_download(MODEL_REPO))
        self.manifest = read_manifest(self.weights)
        device = device or ("cuda" if torch.cuda.is_available()
                            else "mps" if torch.backends.mps.is_available() else "cpu")
        ckpt = Path(snapshot_download(self.manifest["base_model"], revision=self.manifest["revision"],
                                      ignore_patterns=["locate-span/*"]))
        sys.path.insert(0, str(ckpt / "source" / "src"))
        from pplx_decider import Decider
        from peft import LoraConfig, inject_adapter_in_model

        self.dec = Decider.from_pretrained(ckpt, device=device, mode="separate", locate=False)
        cfg = json.loads((self.weights / self.manifest["components"]["coiling"]["seeds"][0]
                          / "adapter_config.json").read_text())
        inject_adapter_in_model(LoraConfig(r=cfg["r"], lora_alpha=cfg["lora_alpha"], lora_dropout=0.0,
                                           target_modules=cfg["target_modules"], bias="none"), self.dec.backbone)
        for name, p in self.dec.backbone.named_parameters():  # LoRA weights in float32, as in training
            if "lora_" in name and p.dtype != torch.float32:
                p.data = p.data.float()
        self.lora_keys = {k for k in self.dec.backbone.state_dict() if "lora_" in k}
        self.dec.backbone.eval()

    def _load_seed(self, rel: str) -> None:
        from safetensors.torch import load_file
        sd = load_file(str(self.weights / rel / "adapter_model.safetensors"))
        missing, unknown = self.lora_keys - set(sd), set(sd) - self.lora_keys
        if missing or unknown:
            raise ValueError(f"adapter {rel}: {len(missing)} missing, {len(unknown)} unexpected tensors")
        self.dec.backbone.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)

    def predict(self, case: dict[str, Any]) -> dict[str, float]:
        out: dict[str, float] = {}
        with self.torch.no_grad():
            for comp, req in build_requests(case).items():
                spec = self.manifest["components"][comp]
                seeds = []
                for rel in spec["seeds"]:
                    self._load_seed(rel)
                    seeds.append(self.dec.logits([req])[0])
                out.update(combine(seeds, float(spec["temperature"])))
        return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("case", type=Path)
    ap.add_argument("--device", default=None)
    ap.add_argument("--weights", type=Path, default=None, help="local copy of the release (default: download)")
    a = ap.parse_args(argv)
    probs = OcclusionDecider(a.weights, a.device).predict(json.loads(a.case.read_text()))
    print(json.dumps({k: round(v, 4) for k, v in probs.items()}, indent=1))


if __name__ == "__main__":
    main()
