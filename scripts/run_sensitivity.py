# scripts/run_sensitivity.py
import os
import math
import json
import argparse
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# -----------------------------
# Utilities
# -----------------------------
def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def get_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)

# -----------------------------
# Metrics
# -----------------------------
@torch.no_grad()
def compute_ppl(model, input_ids: torch.Tensor, attention_mask: torch.Tensor, batch_size: int) -> float:
    """
    PPL = exp(mean NLL per token), ignoring padding tokens.
    For GPT2, labels = input_ids; model shifts internally.
    """
    model.eval()
    nll_sum = 0.0
    tok_count = 0

    for i in range(0, input_ids.size(0), batch_size):
        ids = input_ids[i:i+batch_size]
        am = attention_mask[i:i+batch_size]
        outputs = model(input_ids=ids, attention_mask=am, labels=ids)
        # outputs.loss is mean over non-ignored tokens by HF implementation; however it includes pad tokens unless masked.
        # To be safe, compute token-level NLL manually using logits.
        logits = outputs.logits  # [B,T,V]
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = ids[:, 1:].contiguous()
        shift_mask = am[:, 1:].contiguous()

        log_probs = F.log_softmax(shift_logits, dim=-1)
        nll = -log_probs.gather(dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)  # [B,T-1]
        nll = nll * shift_mask
        nll_sum += float(nll.sum().item())
        tok_count += int(shift_mask.sum().item())

    mean_nll = nll_sum / max(tok_count, 1)
    ppl = float(math.exp(mean_nll))
    return ppl

@torch.no_grad()
def compute_top1_flip_and_js(
    model_base,
    model_pert,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    batch_size: int,
    topk: int = 50
) -> Tuple[float, float]:
    """
    Local metrics computed on next-token distributions:
    - Top-1 flip rate: fraction of positions where argmax token changes
    - JS divergence: computed on top-k union approximation (for efficiency)
    """
    model_base.eval()
    model_pert.eval()

    flip_count = 0
    pos_count = 0
    js_sum = 0.0

    for i in range(0, input_ids.size(0), batch_size):
        ids = input_ids[i:i+batch_size]
        am = attention_mask[i:i+batch_size]

        out_b = model_base(input_ids=ids, attention_mask=am)
        out_p = model_pert(input_ids=ids, attention_mask=am)

        # next-token prediction uses logits at positions [:, :-1]
        logits_b = out_b.logits[:, :-1, :]  # [B,T-1,V]
        logits_p = out_p.logits[:, :-1, :]

        mask = am[:, 1:]  # [B,T-1] valid positions (excluding first token)
        if mask.sum() == 0:
            continue

        # Top-1 flip
        top1_b = torch.argmax(logits_b, dim=-1)  # [B,T-1]
        top1_p = torch.argmax(logits_p, dim=-1)
        diff = (top1_b != top1_p) & (mask.bool())
        flip_count += int(diff.sum().item())
        pos_count += int(mask.sum().item())

        # JS divergence on approximate support
        # For each position, take topk indices from both, form union support, compute JS
        # Efficient enough for moderate sizes.
        # Flatten B*(T-1) positions
        B, TT, V = logits_b.shape
        logits_b_f = logits_b.reshape(-1, V)
        logits_p_f = logits_p.reshape(-1, V)
        mask_f = mask.reshape(-1).bool()

        if mask_f.sum() == 0:
            continue

        logits_b_f = logits_b_f[mask_f]
        logits_p_f = logits_p_f[mask_f]

        # topk indices
        kb = torch.topk(logits_b_f, k=min(topk, V), dim=-1).indices
        kp = torch.topk(logits_p_f, k=min(topk, V), dim=-1).indices
        # union support: concatenate then unique per row (row-wise unique is expensive).
        # Approximation: use concatenation and treat duplicates by scatter max; we build a support tensor by taking both sets.
        support = torch.cat([kb, kp], dim=-1)  # [Npos, 2k]

        # Gather logits on support
        lb = logits_b_f.gather(dim=-1, index=support)
        lp = logits_p_f.gather(dim=-1, index=support)

        pb = F.softmax(lb, dim=-1)
        pp = F.softmax(lp, dim=-1)
        m = 0.5 * (pb + pp)
        # JS = 0.5*KL(pb||m) + 0.5*KL(pp||m)
        kl_b = (pb * (torch.log(pb + 1e-12) - torch.log(m + 1e-12))).sum(dim=-1)
        kl_p = (pp * (torch.log(pp + 1e-12) - torch.log(m + 1e-12))).sum(dim=-1)
        js = 0.5 * (kl_b + kl_p)
        js_sum += float(js.mean().item())

    flip_rate = flip_count / max(pos_count, 1)
    js_mean = js_sum / max((input_ids.size(0) // batch_size) + 1, 1)  # coarse normalization
    return float(flip_rate), float(js_mean)

# -----------------------------
# Perturbation targeting
# -----------------------------
@dataclass
class UnitSpec:
    unit_type: str   # embedding | block | block_attn | block_ffn
    unit_id: int     # emb => -1, blocks => 0..11

def iter_params_for_unit(model, spec: UnitSpec):
    """
    Yield parameters (tensors) belonging to the specified unit.
    GPT-2 in HuggingFace: model.transformer.wte, model.transformer.wpe, model.transformer.h[i]
    Block has .attn and .mlp
    """
    if spec.unit_type == "embedding":
        # word + position embeddings
        yield model.transformer.wte.weight
        yield model.transformer.wpe.weight
        return

    if spec.unit_type in ("block", "block_attn", "block_ffn"):
        i = spec.unit_id
        block = model.transformer.h[i]
        if spec.unit_type == "block":
            for p in block.parameters():
                yield p
            return
        if spec.unit_type == "block_attn":
            for p in block.attn.parameters():
                yield p
            return
        if spec.unit_type == "block_ffn":
            for p in block.mlp.parameters():
                yield p
            return

    raise ValueError(f"Unknown unit spec: {spec}")

@torch.no_grad()
def apply_perturbation_inplace(model, spec: UnitSpec, perturb_type: str, epsilon: float, seed: int):
    """
    Apply perturbation to the specified unit in-place, returning a backup dict
    that can be used to restore.
    """
    set_seed(seed)
    backups = []

    for p in iter_params_for_unit(model, spec):
        if p is None:
            continue
        if not torch.is_floating_point(p):
            continue
        orig = p.detach().clone()
        delta = torch.randn_like(p)

        if perturb_type == "additive":
            p.add_(epsilon * delta)
        elif perturb_type == "scaling":
            p.mul_(1.0 + epsilon * delta)
        else:
            raise ValueError(f"Unknown perturb_type: {perturb_type}")

        backups.append((p, orig))

    return backups

@torch.no_grad()
def restore_from_backups(backups):
    for p, orig in backups:
        p.copy_(orig)

# -----------------------------
# Experiment runner
# -----------------------------
def parse_units(units_str: str) -> List[UnitSpec]:
    """
    units_str examples:
      "embedding,block:0-11"
      "embedding,block_attn:0-11,block_ffn:0-11"
      "block:0-11"
    """
    units = []
    parts = [x.strip() for x in units_str.split(",") if x.strip()]
    for part in parts:
        if ":" not in part:
            # single unit type without id => embedding
            if part != "embedding":
                raise ValueError("Only 'embedding' can omit ids. For blocks, use 'block:0-11'.")
            units.append(UnitSpec("embedding", -1))
            continue

        utype, rng = part.split(":")
        utype = utype.strip()
        rng = rng.strip()
        if "-" in rng:
            a, b = rng.split("-")
            a, b = int(a), int(b)
            for i in range(a, b+1):
                units.append(UnitSpec(utype, i))
        else:
            units.append(UnitSpec(utype, int(rng)))
    return units

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_name", type=str, required=True)
    parser.add_argument("--subset_path", type=str, default="data/wikitext2_val1000_gpt2.pt")
    parser.add_argument("--model_name", type=str, default="gpt2")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--batch_size", type=int, default=8)

    parser.add_argument("--units", type=str, required=True,
                        help="e.g. 'embedding,block:0-11' or 'embedding,block_attn:0-11,block_ffn:0-11'")
    parser.add_argument("--perturb_types", type=str, default="additive,scaling")
    parser.add_argument("--epsilons", type=str, default="1e-5,3e-5,1e-4,3e-4,1e-3")
    parser.add_argument("--runs", type=int, default=5)

    parser.add_argument("--topk_js", type=int, default=50)
    args = parser.parse_args()

    out_dir = os.path.join("results", args.exp_name)
    ensure_dir(out_dir)

    # Save config for reproducibility
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    device = get_device(args.device)

    payload = torch.load(args.subset_path, map_location="cpu")
    input_ids = payload["input_ids"]
    attention_mask = payload["attention_mask"]

    # Load model (baseline) once
    # Note: We'll clone weights by reloading another model for perturbed evaluation to avoid cross-contamination.
    model_base = AutoModelForCausalLM.from_pretrained(args.model_name)
    model_base.to(device)

    # Baseline metrics once
    input_ids_d = input_ids.to(device)
    attention_mask_d = attention_mask.to(device)

    print("Computing baseline PPL...")
    base_ppl = compute_ppl(model_base, input_ids_d, attention_mask_d, args.batch_size)
    print(f"Baseline PPL: {base_ppl:.4f}")

    units = parse_units(args.units)
    perturb_types = [x.strip() for x in args.perturb_types.split(",") if x.strip()]
    epsilons = [float(x) for x in args.epsilons.split(",") if x.strip()]

    rows = []
    total = len(units) * len(perturb_types) * len(epsilons) * args.runs
    pbar = tqdm(total=total, desc="Running experiments")

    for spec in units:
        for ptype in perturb_types:
            for eps in epsilons:
                for run_id in range(args.runs):
                    seed = 10_000 + run_id  # stable seeds per run
                    # Fresh perturbed model each run to keep things clean
                    model_pert = AutoModelForCausalLM.from_pretrained(args.model_name).to(device)
                    model_pert.eval()

                    # Apply perturbation
                    backups = apply_perturbation_inplace(model_pert, spec, ptype, eps, seed)

                    # Compute perturbed PPL
                    ppl_pert = compute_ppl(model_pert, input_ids_d, attention_mask_d, args.batch_size)
                    delta_ppl = ppl_pert - base_ppl

                    # Local metrics: flip rate + JS
                    flip_rate, js_div = compute_top1_flip_and_js(
                        model_base=model_base,
                        model_pert=model_pert,
                        input_ids=input_ids_d,
                        attention_mask=attention_mask_d,
                        batch_size=args.batch_size,
                        topk=args.topk_js
                    )

                    # Restore (not strictly needed since model_pert is thrown away, but keeps semantics correct)
                    restore_from_backups(backups)

                    row = {
                        "exp_name": args.exp_name,
                        "model_name": args.model_name,
                        "subset_path": args.subset_path,
                        "subset_n": int(payload["n_samples"]),
                        "max_length": int(payload["max_length"]),
                        "unit_type": spec.unit_type,
                        "unit_id": spec.unit_id,
                        "perturb_type": ptype,
                        "epsilon": eps,
                        "run_id": run_id,
                        "seed": seed,
                        "baseline_ppl": base_ppl,
                        "perturbed_ppl": ppl_pert,
                        "delta_ppl": delta_ppl,
                        "top1_flip_rate": flip_rate,
                        "js_divergence_topk": js_div,
                    }
                    rows.append(row)

                    # Incremental save (safer for long runs)
                    if len(rows) % 20 == 0:
                        df = pd.DataFrame(rows)
                        df.to_csv(os.path.join(out_dir, "metrics.csv"), index=False)

                    pbar.update(1)

    pbar.close()
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "metrics.csv"), index=False)
    print(f"Saved metrics to {os.path.join(out_dir, 'metrics.csv')}")

if __name__ == "__main__":
    main()

"""
实验A：
python scripts/run_sensitivity.py \
  --exp_name expA_layer_rank \
  --subset_path data/wikitext2_val1000_gpt2.pt \
  --units "embedding,block:0-11" \
  --perturb_types "additive,scaling" \
  --epsilons "1e-4" \
  --runs 5 \
  --batch_size 8

实验B：
python scripts/run_sensitivity.py \
  --exp_name expB_eps_sweep \
  --subset_path data/wikitext2_val1000_gpt2.pt \
  --units "embedding,block:0-11" \
  --perturb_types "additive,scaling" \
  --epsilons "1e-5,3e-5,1e-4,3e-4,1e-3" \
  --runs 5 \
  --batch_size 8

实验E：
python scripts/run_sensitivity.py \
  --exp_name expE_attn_ffn \
  --subset_path data/wikitext2_val1000_gpt2.pt \
  --units "block_attn:0-11,block_ffn:0-11" \
  --perturb_types "additive,scaling" \
  --epsilons "1e-4,1e-3" \
  --runs 5 \
  --batch_size 8

"""