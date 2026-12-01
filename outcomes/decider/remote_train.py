#!/usr/bin/env python3
"""Fine-tune perplexity-ai/pplx-decider-flash-v1.3 into the aneurysm occlusion decision model (GPU host).

Self-contained: needs only the job's data/*.jsonl, the Hugging Face checkpoint (downloaded here) and its bundled
`pplx_decider` source. The decider is loaded exactly as released (noncausal full attention, readout at each
question marker); LoRA adapters are injected into the language-model linear layers; the readout head stays frozen.
Training uses the released training layout ("isolated": one sequence per patient state, each question attends to
the state and itself) on the readout's yes/no logits at the checkpoint's saved temperature.

Losses (--loss):
  group  Each (cohort, question) is a group with an observed y of n. The mean predicted probability over the
         group's patients is scored against the observed rate (binomial cross-entropy, n capped at N_CAP, times the
         row weight). A real patient is a group of one with y in {0, 1}, so real outcomes use the same loss.
         --aux adds that fraction of the per-patient soft-label loss (the meta-regression teacher).
  soft   Per-patient soft labels only (v0).

Outputs in --out: logits_<phase>_<split>.jsonl (raw [false, true] readout logits per question, before temperature),
train_log.jsonl, adapter/ (LoRA weights + config), env.json and DONE. All scoring happens off the GPU host.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

N_CAP = 100


def load_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    out = []
    with open(path) as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
                if limit and len(out) >= limit:
                    break
    return out


def log(out: Path, rec: dict) -> None:
    rec = {"t": round(time.time(), 1), **rec}
    print(json.dumps(rec), flush=True)
    with open(out / "train_log.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


def eval_splits(job: Path) -> list[str]:
    return sorted(p.stem for p in (job / "data").glob("*.jsonl") if p.stem != "train" and not p.name.startswith("._"))


def dump_logits(dec, examples: list[dict], path: Path, chunk: int = 512) -> None:
    dec.mode = "separate"  # the evaluated computation: each question in its own sequence
    with open(path, "w") as f:
        for i in range(0, len(examples), chunk):
            part = examples[i:i + chunk]
            for ex, lg in zip(part, dec.logits([ex["request"] for ex in part]), strict=True):
                f.write(json.dumps({"id": ex["id"], "logits": lg}) + "\n")


def lora_targets(torch, backbone, min_dim: int = 64) -> list[str]:
    names = []
    for name, mod in backbone.named_modules():
        if ".language_model." in f".{name}." and isinstance(mod, torch.nn.Linear):
            if min(mod.in_features, mod.out_features) >= min_dim:
                names.append(name)
    return names


# ------------------------------------------------------------------ groups (pure Python, unit-tested locally)
def group_table(examples: list[dict], keys_of, real_weight: float = 1.0
                ) -> tuple[list[list[int]], list[tuple[float, float, float]]]:
    """Per example, the group id of each question (in `keys_of(i)` order); and per group (rate, n_eff, w).

    rate is the continuity-corrected observed rate for a cohort (n > 1) and the outcome itself for a patient.
    real_weight multiplies the weight of real patients (examples without a cohort observed with n = 1)."""
    ids: dict[tuple[str, str], int] = {}
    table: list[tuple[float, float, float]] = []
    gids = []
    for i, ex in enumerate(examples):
        row = []
        for k in keys_of(i):
            g = (ex.get("cohort") or ex["id"], k)
            if g not in ids:
                o = ex["obs"][k]
                y, n, w = float(o["y"]), float(o["n"]), float(o.get("w", 1.0))
                rate = y if n <= 1 else (y + 0.5) / (n + 1.0)
                if n <= 1 and not ex.get("cohort"):
                    w *= real_weight
                ids[g] = len(table)
                table.append((rate, min(n, N_CAP), w))
            row.append(ids[g])
        gids.append(row)
    return gids, table


def cohort_batches(examples: list[dict], lengths: list[int], budget: int, shuffle: bool, rng=random):
    """Batches of whole cohorts (a group's patients must share a batch), padded size within `budget`."""
    by = defaultdict(list)
    for i, ex in enumerate(examples):
        by[ex.get("cohort") or ex["id"]].append(i)
    order = list(by)
    if shuffle:
        rng.shuffle(order)
    else:
        order.sort(key=lambda c: max(lengths[i] for i in by[c]))
    cur, longest = [], 0
    for c in order:
        idx = by[c]
        L = max(lengths[i] for i in idx)
        if cur and (len(cur) + len(idx)) * max(longest, L) > budget:
            yield cur
            cur, longest = [], 0
        cur += idx
        longest = max(longest, L)
    if cur:
        yield cur


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="perplexity-ai/pplx-decider-flash-v1.3")
    ap.add_argument("--revision", required=True)
    ap.add_argument("--job", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--loss", choices=("group", "soft"), default="group")
    ap.add_argument("--aux", type=float, default=0.0, help="weight of the per-patient soft-label loss (group mode)")
    ap.add_argument("--real-weight", type=float, default=1.0,
                    help="training-loss weight of each real patient relative to one capped cohort patient")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--batch-tokens", type=int, default=24576)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="examples per split (smoke runs)")
    ap.add_argument("--skip-zero-shot", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--adapter", type=Path, default=None, help="load trained LoRA weights (adapter/ dir) instead of training")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    import torch
    from huggingface_hub import snapshot_download

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    ckpt = Path(snapshot_download(a.model, revision=a.revision, ignore_patterns=["locate-span/*"]))
    sys.path.insert(0, str(ckpt / "source" / "src"))
    from pplx_decider import Decider
    from pplx_decider.model import question_layout
    from pplx_decider.protocol import left_pad

    lim = a.limit or None
    splits = eval_splits(a.job)
    data = {s: load_jsonl(a.job / "data" / f"{s}.jsonl", lim) for s in ["train"] + splits
            if (a.job / "data" / f"{s}.jsonl").exists()}
    dec = Decider.from_pretrained(ckpt, device="cuda", mode="separate", locate=False)
    T0 = dec.temperature
    env = {"model": a.model, "revision": a.revision, "checkpoint": str(ckpt), "temperature0": T0,
           "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
           "args": {k: str(v) for k, v in vars(a).items()}, "sizes": {k: len(v) for k, v in data.items()}}
    try:
        import peft
        import transformers
        env.update(transformers=transformers.__version__, peft=peft.__version__)
    except Exception as exc:  # noqa: BLE001
        env["version_error"] = repr(exc)
    (a.out / "env.json").write_text(json.dumps(env, indent=1))
    log(a.out, {"event": "loaded", **env["sizes"], "T0": T0})

    if not a.skip_zero_shot:
        for s in splits:
            t = time.time()
            dump_logits(dec, data[s], a.out / f"logits_zs_{s}.jsonl")
            log(a.out, {"event": "zero_shot", "split": s, "n": len(data[s]), "sec": round(time.time() - t, 1)})

    # ---- LoRA
    from peft import LoraConfig, inject_adapter_in_model
    from safetensors.torch import save_file

    targets = lora_targets(torch, dec.backbone)
    cfg = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=0.0, target_modules=targets, bias="none")
    inject_adapter_in_model(cfg, dec.backbone)
    params = []
    for name, p in dec.backbone.named_parameters():
        p.requires_grad = "lora_" in name
        if p.requires_grad:
            if p.dtype != torch.float32:
                p.data = p.data.float()
            params.append(p)
    n_train = sum(p.numel() for p in params)
    if a.adapter is not None:  # evaluation only: trained adapter weights, logits for every split, no training
        from safetensors.torch import load_file
        sd = load_file(str(a.adapter / "adapter_model.safetensors"))
        own = {k for k in dec.backbone.state_dict() if "lora_" in k}
        missing, unknown = own - set(sd), set(sd) - own
        if missing or unknown:
            raise SystemExit(f"adapter mismatch: {len(missing)} missing, {len(unknown)} unexpected")
        dec.backbone.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)
        dec.backbone.eval()
        log(a.out, {"event": "adapter_loaded", "tensors": len(sd), "path": str(a.adapter)})
        with torch.no_grad():
            for s in splits:
                dump_logits(dec, data[s], a.out / f"logits_ft_{s}.jsonl")
                log(a.out, {"event": "fine_tuned_logits", "split": s, "n": len(data[s])})
        (a.out / "DONE").write_text("ok\n")
        return
    log(a.out, {"event": "lora", "modules": len(targets), "trainable": n_train, "example_targets": targets[:6]})
    dec.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # ---- encode once (isolated layout: one sequence per state)
    def encode(examples, real_weight=1.0):
        chunks = []
        for ex in examples:
            plan = dec.encoder.plan(ex["request"], None, "isolated")
            assert len(plan) == 1
            chunks.append(plan[0])
        gids, table = group_table(examples, lambda i: chunks[i].keys, real_weight)
        soft = [[ex.get("targets", {}).get(k) for k in c.keys] for ex, c in zip(examples, chunks, strict=True)]
        sw = [[ex.get("weights", {}).get(k, 0.0) for k in c.keys] for ex, c in zip(examples, chunks, strict=True)]
        return {"ex": examples, "chunks": chunks, "gids": gids, "table": torch.tensor(table, dtype=torch.float32),
                "soft": soft, "sw": sw, "lengths": [c.length for c in chunks]}

    t = time.time()
    enc = {"train": encode(data["train"], a.real_weight), "val": encode(data["val"])}
    sw_all = [w for row in enc["train"]["sw"] for w in row if w]
    wmean = sum(sw_all) / max(1, len(sw_all))
    log(a.out, {"event": "encoded", "train": len(data["train"]), "val": len(data["val"]),
                "groups_train": int(enc["train"]["table"].shape[0]), "sec": round(time.time() - t, 1),
                "max_len": max(enc["train"]["lengths"]), "mean_soft_weight": wmean})

    def batches(E, budget, shuffle):
        if a.loss == "group":
            yield from cohort_batches(E["ex"], E["lengths"], budget, shuffle)
            return
        order = list(range(len(E["ex"])))
        if shuffle:
            random.shuffle(order)
        else:
            order.sort(key=lambda i: E["lengths"][i])
        cur, longest = [], 0
        for i in order:
            L = E["lengths"][i]
            if cur and (len(cur) + 1) * max(longest, L) > budget:
                yield cur
                cur, longest = [], 0
            cur.append(i)
            longest = max(longest, L)
        if cur:
            yield cur

    def batch_loss(E, idx):
        """Returns (group loss sum, group weight sum, soft loss sum, soft weight sum)."""
        chunks = [E["chunks"][i] for i in idx]
        inputs = {k: v.to("cuda") for k, v in left_pad(chunks, dec.encoder.pad_id).items()}
        isolated = any(len(c.keys) > 1 for c in chunks)
        dec.isolation.layout = question_layout(chunks, inputs["attention_mask"]) if isolated else None
        hidden = dec.backbone(**inputs, use_cache=False).last_hidden_state
        offs = [inputs["input_ids"].shape[1] - c.length for c in chunks]
        rows = torch.cat([torch.full((len(c.keys),), j) for j, c in enumerate(chunks)]).to("cuda")
        cols = torch.cat([c.markers + offs[j] for j, c in enumerate(chunks)]).to("cuda")
        lp = torch.log_softmax(dec.readout(hidden[rows, cols]).float()[:, :2] / T0, -1)  # noul: [false, true]
        zero = lp.new_zeros(())
        # per-patient soft labels (teacher)
        tg = [x for i in idx for x in E["soft"][i]]
        ws = [x for i in idx for x in E["sw"][i]]
        present = [x is not None for x in tg]
        s_l, s_w = zero, zero
        if any(present):
            mask = torch.tensor(present, device="cuda", dtype=torch.float32)
            tgt = torch.tensor([x if x is not None else 0.0 for x in tg], device="cuda")
            w = torch.tensor(ws, device="cuda") / wmean * mask
            ce = -(tgt * lp[:, 1] + (1 - tgt) * lp[:, 0])
            s_l, s_w = (w * ce).sum(), w.sum()
        # group loss: mean predicted probability of the group's patients vs the observed rate
        g = torch.tensor([x for i in idx for x in E["gids"][i]], device="cuda")
        uniq, inv = torch.unique(g, return_inverse=True)
        p = lp[:, 1].exp()
        num = lp.new_zeros(len(uniq)).index_add(0, inv, p)
        den = lp.new_zeros(len(uniq)).index_add(0, inv, torch.ones_like(p))
        pbar = (num / den).clamp(1e-4, 1 - 1e-4)
        tab = E["table"][uniq.cpu()].to("cuda")
        rate, ne, w = tab[:, 0], tab[:, 1], tab[:, 2]
        gw = ne * w
        gce = -(rate * pbar.log() + (1 - rate) * (1 - pbar).log())
        return (gw * gce).sum(), gw.sum(), s_l, s_w

    def objective(parts):
        g_l, g_w, s_l, s_w = parts
        if a.loss == "soft":
            return s_l / s_w.clamp_min(1e-9)
        out = g_l / g_w.clamp_min(1e-9)
        if a.aux > 0 and float(s_w) > 0:
            out = out + a.aux * s_l / s_w
        return out

    steps_per_epoch = sum(1 for _ in batches(enc["train"], a.batch_tokens, False))
    total = a.max_steps or max(1, int(math.ceil(steps_per_epoch * a.epochs)))
    warm = max(1, int(0.05 * total))
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))))

    def val_loss():
        dec.backbone.eval()
        acc = [0.0, 0.0, 0.0, 0.0]
        with torch.no_grad():
            for idx in batches(enc["val"], a.batch_tokens * 2, False):
                parts = batch_loss(enc["val"], idx)
                acc = [x + float(y) for x, y in zip(acc, parts, strict=True)]
        dec.isolation.layout = None
        dec.backbone.train()
        return {"val_group": acc[0] / max(acc[1], 1e-9), "val_soft": acc[2] / max(acc[3], 1e-9)}

    log(a.out, {"event": "train_start", "steps": total, "steps_per_epoch": steps_per_epoch, **val_loss()})
    dec.backbone.train()
    step, t0, toks = 0, time.time(), 0
    done = False
    while not done:
        for idx in batches(enc["train"], a.batch_tokens, True):
            loss = objective(batch_loss(enc["train"], idx))
            loss.backward()
            dec.isolation.layout = None
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}")
            step += 1
            toks += sum(enc["train"]["lengths"][i] for i in idx)
            if step % 10 == 0 or step == 1:
                log(a.out, {"event": "step", "step": step, "loss": float(loss), "grad_norm": float(gn),
                            "lr": sched.get_last_lr()[0], "tok_per_s": round(toks / (time.time() - t0))})
            if step % max(1, steps_per_epoch) == 0:
                log(a.out, {"event": "epoch", "step": step, **val_loss()})
            if step >= total:
                done = True
                break
    log(a.out, {"event": "train_end", "step": step, "sec": round(time.time() - t0), **val_loss()})

    dec.backbone.gradient_checkpointing_disable()
    dec.backbone.eval()
    adir = a.out / "adapter"
    adir.mkdir(exist_ok=True)
    sd = {k: v.detach().to(torch.bfloat16).contiguous().cpu() for k, v in dec.backbone.state_dict().items()
          if "lora_" in k}
    save_file(sd, str(adir / "adapter_model.safetensors"))
    (adir / "adapter_config.json").write_text(json.dumps({
        "base_model": a.model, "revision": a.revision, "r": a.rank, "lora_alpha": a.alpha,
        "target_modules": targets, "inject_into": "Decider.backbone", "temperature0": T0, "loss": a.loss,
        "aux": a.aux, "trainable_params": n_train, "steps": step}, indent=1))
    with torch.no_grad():
        for s in splits:
            t = time.time()
            dump_logits(dec, data[s], a.out / f"logits_ft_{s}.jsonl")
            log(a.out, {"event": "fine_tuned_logits", "split": s, "n": len(data[s]), "sec": round(time.time() - t, 1)})
    (a.out / "DONE").write_text("ok\n")


if __name__ == "__main__":
    main()
