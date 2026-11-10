#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import math
import argparse
from dataclasses import dataclass
from typing import Dict, List, Tuple, Iterable, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel

# -----------------------------
# Utilities: unit parsing
# -----------------------------

def parse_units(units_str: str) -> List[Tuple[str, List[int]]]:
    """
    Parse a unit spec like:
      "embedding:0,block:0-11,block_attn:0-11,block_ffn:0-11"
    Returns: list of (unit_type, [ids])
    """
    out = []
    if not units_str:
        return out
    chunks = [c.strip() for c in units_str.split(",") if c.strip()]
    for ch in chunks:
        if ":" not in ch:
            raise ValueError(f"Bad units chunk: {ch}")
        ut, ids = ch.split(":", 1)
        ut = ut.strip()
        ids = ids.strip()
        if ids == "all":
            # caller must expand if needed
            out.append((ut, [-1]))
            continue
        id_list = []
        for part in ids.split(";"):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                a, b = part.split("-", 1)
                a, b = int(a), int(b)
                id_list.extend(list(range(a, b + 1)))
            else:
                id_list.append(int(part))
        out.append((ut, sorted(set(id_list))))
    return out

def expand_units_for_gpt2(units: List[Tuple[str, List[int]]], n_layer: int) -> List[Tuple[str, int]]:
    """
    Expand units to concrete (unit_type, unit_id).
    Supports:
      embedding:0
      block:0-11
      block_attn:0-11
      block_ffn:0-11
    """
    expanded = []
    for ut, ids in units:
        if ids == [-1]:
            if ut == "embedding":
                expanded.append((ut, 0))
            elif ut in ("block", "block_attn", "block_ffn"):
                for i in range(n_layer):
                    expanded.append((ut, i))
            else:
                raise ValueError(f"Unsupported 'all' for unit_type={ut}")
        else:
            for i in ids:
                if ut == "embedding" and i != 0:
                    raise ValueError("GPT2 embedding unit_id must be 0")
                if ut in ("block", "block_attn", "block_ffn") and (i < 0 or i >= n_layer):
                    raise ValueError(f"{ut}:{i} out of range [0,{n_layer-1}]")
                expanded.append((ut, i))
    return expanded

# -----------------------------
# Parameter grouping
# -----------------------------

def named_parameters_by_unit(model: GPT2LMHeadModel, unit_type: str, unit_id: int) -> List[Tuple[str, torch.nn.Parameter]]:
    """
    Return list of (name, param) belonging to a unit.
    Assumes GPT-2 structure:
      - embeddings: transformer.wte / transformer.wpe
      - blocks: transformer.h.{i}.*
      - attention in a block: transformer.h.{i}.attn.*
      - ffn in a block: transformer.h.{i}.mlp.*
    """
    pairs = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if unit_type == "embedding":
            if name.startswith("transformer.wte.") or name.startswith("transformer.wpe."):
                pairs.append((name, p))
        elif unit_type == "block":
            prefix = f"transformer.h.{unit_id}."
            if name.startswith(prefix):
                pairs.append((name, p))
        elif unit_type == "block_attn":
            prefix = f"transformer.h.{unit_id}.attn."
            if name.startswith(prefix):
                pairs.append((name, p))
        elif unit_type == "block_ffn":
            prefix = f"transformer.h.{unit_id}.mlp."
            if name.startswith(prefix):
                pairs.append((name, p))
        else:
            raise ValueError(f"Unsupported unit_type={unit_type}")
    if len(pairs) == 0:
        raise RuntimeError(f"No parameters matched for unit {unit_type}:{unit_id}")
    return pairs

def group_param_list(param_pairs: List[Tuple[str, torch.nn.Parameter]]) -> List[torch.nn.Parameter]:
    return [p for _, p in param_pairs]

# -----------------------------
# Data loading
# -----------------------------

def load_subset_pt(path: str) -> Dict[str, torch.Tensor]:
    """
    Expects a torch-saved dict with at least:
      input_ids: [N, T]
      attention_mask: [N, T] (optional)
    """
    obj = torch.load(path, map_location="cpu")
    if not isinstance(obj, dict) or "input_ids" not in obj:
        raise ValueError(f"Bad subset file: {path}. Expected dict with 'input_ids'.")
    return obj

def make_batches(input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor], batch_size: int) -> Iterable[Dict[str, torch.Tensor]]:
    n = input_ids.size(0)
    for i in range(0, n, batch_size):
        batch = {"input_ids": input_ids[i:i+batch_size]}
        if attention_mask is not None:
            batch["attention_mask"] = attention_mask[i:i+batch_size]
        yield batch

# -----------------------------
# Metrics helpers
# -----------------------------

def spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    # simple spearman without scipy: rank then pearson
    def rankdata(x):
        temp = x.argsort()
        ranks = np.empty_like(temp, dtype=np.float64)
        ranks[temp] = np.arange(len(x), dtype=np.float64)
        return ranks
    ra, rb = rankdata(a), rankdata(b)
    ra = (ra - ra.mean()) / (ra.std() + 1e-12)
    rb = (rb - rb.mean()) / (rb.std() + 1e-12)
    return float((ra * rb).mean())

def dcg_at_k(rels: List[float], k: int) -> float:
    rels = rels[:k]
    s = 0.0
    for i, r in enumerate(rels, start=1):
        s += (2.0**r - 1.0) / math.log2(i + 1.0)
    return s

def ndcg_at_k(pred_order: List[str], true_rels: Dict[str, float], k: int) -> float:
    rels = [true_rels.get(u, 0.0) for u in pred_order[:k]]
    ideal = sorted(true_rels.values(), reverse=True)
    denom = dcg_at_k(ideal, k) + 1e-12
    return dcg_at_k(rels, k) / denom

# -----------------------------
# Proxy scoring
# -----------------------------

@torch.no_grad()
def compute_ppl(model, batch, device) -> float:
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch.get("attention_mask", None)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
    loss = outputs.loss.detach().float().item()
    return float(math.exp(min(20.0, loss)))  # guard overflow

def proxy_grad_norm(model, unit_params: List[torch.nn.Parameter], batches: Iterable[Dict[str, torch.Tensor]], device: str) -> float:
    model.train()
    for p in model.parameters():
        p.grad = None

    total = 0.0
    count = 0
    for batch in batches:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch.get("attention_mask", None)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        out = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
        loss = out.loss
        loss.backward()

        # accumulate grad norm for this unit
        g2 = 0.0
        for p in unit_params:
            if p.grad is None:
                continue
            g2 += float(torch.sum(p.grad.detach().float() ** 2).item())
        total += math.sqrt(g2 + 1e-12)
        count += 1

        # clear grads to keep memory stable
        for p in model.parameters():
            p.grad = None

    return total / max(1, count)

def proxy_linear_approx(model, unit_params: List[torch.nn.Parameter], batches: Iterable[Dict[str, torch.Tensor]], device: str, seed: int = 0) -> float:
    """
    S_lin = | <grad, delta> | where delta is random direction with same shape.
    Needs grad; computed similarly to grad_norm but with inner product.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    model.train()
    for p in model.parameters():
        p.grad = None

    total = 0.0
    count = 0
    for batch in batches:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch.get("attention_mask", None)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        out = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
        loss = out.loss
        loss.backward()

        ip = 0.0
        for p in unit_params:
            if p.grad is None:
                continue
            # Rademacher direction {-1, +1}
            delta = torch.empty_like(p.grad, dtype=torch.float32).random_(0, 2) * 2 - 1
            ip += float(torch.sum(p.grad.detach().float() * delta).item())
        total += abs(ip)
        count += 1

        for p in model.parameters():
            p.grad = None

    return total / max(1, count)

# -----------------------------
# Calibration by tiny perturbation (few evals)
# -----------------------------

def apply_perturb(param_pairs: List[Tuple[str, torch.nn.Parameter]], perturb_type: str, epsilon: float, seed: int):
    """
    In-place perturbation; returns a list of original tensors for restore.
    """
    torch.manual_seed(seed)
    backups = []
    with torch.no_grad():
        for name, p in param_pairs:
            backups.append(p.detach().clone())
            noise = torch.randn_like(p, dtype=torch.float32)
            if perturb_type == "additive":
                p.add_(epsilon * noise.to(p.dtype))
            elif perturb_type == "scaling":
                p.mul_(1.0 + epsilon * noise.to(p.dtype))
            else:
                raise ValueError(f"Unsupported perturb_type={perturb_type}")
    return backups

def restore_perturb(param_pairs: List[Tuple[str, torch.nn.Parameter]], backups: List[torch.Tensor]):
    with torch.no_grad():
        for (name, p), b in zip(param_pairs, backups):
            p.copy_(b)

def calibrate_delta_ppl(model, param_pairs, batches, device, perturb_type, epsilon, seed) -> float:
    """
    Compute ΔPPL = PPL(perturbed) - PPL(original) averaged across batches.
    """
    model.eval()
    base = []
    for batch in batches:
        base.append(compute_ppl(model, batch, device))
    base_ppl = float(np.mean(base))

    backups = apply_perturb(param_pairs, perturb_type, epsilon, seed)
    pert = []
    for batch in batches:
        pert.append(compute_ppl(model, batch, device))
    pert_ppl = float(np.mean(pert))
    restore_perturb(param_pairs, backups)

    return pert_ppl - base_ppl

# -----------------------------
# Main
# -----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_name", type=str, required=True)
    ap.add_argument("--model_name", type=str, default="gpt2")
    ap.add_argument("--subset_path", type=str, required=True)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_batches", type=int, default=20, help="use only first N batches for proxy (lightweight)")
    ap.add_argument("--units", type=str, default="embedding:0,block:0-11")
    ap.add_argument("--proxy", type=str, default="grad_norm", choices=["grad_norm", "linear"])
    ap.add_argument("--coarse_to_fine", action="store_true")
    ap.add_argument("--fine_units", type=str, default="block_attn:0-11,block_ffn:0-11")

    # calibration
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--calib_top_m", type=int, default=6)
    ap.add_argument("--calib_perturb_type", type=str, default="additive", choices=["additive", "scaling"])
    ap.add_argument("--calib_epsilon", type=float, default=1e-4)
    ap.add_argument("--calib_seed", type=int, default=0)

    # fusion
    ap.add_argument("--fusion_alpha", type=float, default=0.5, help="final = alpha*proxy_rank + (1-alpha)*calib_rank (rank-based)")
    ap.add_argument("--truth_csv", type=str, default=None)
    ap.add_argument("--truth_metric", type=str, default="delta_ppl", choices=["delta_ppl", "top1_flip_rate"])
    ap.add_argument("--truth_epsilon", type=float, default=1e-4)
    ap.add_argument("--truth_perturb_type", type=str, default="additive", choices=["additive", "scaling"])

    ap.add_argument("--k_list", type=str, default="3,5,8")
    args = ap.parse_args()

    out_dir = os.path.join("results", args.exp_name)
    os.makedirs(out_dir, exist_ok=True)

    # model
    model = GPT2LMHeadModel.from_pretrained(args.model_name)
    model.to(args.device)

    # data
    data = load_subset_pt(args.subset_path)
    input_ids = data["input_ids"]
    attention_mask = data.get("attention_mask", None)

    batches_all = list(make_batches(input_ids, attention_mask, args.batch_size))
    proxy_batches = batches_all[: max(1, min(args.max_batches, len(batches_all)))]
    calib_batches = proxy_batches  # keep same slice for consistency

    # units
    base_units = expand_units_for_gpt2(parse_units(args.units), model.config.n_layer)

    # ---------------- Proxy scoring ----------------
    rows = []
    for ut, uid in base_units:
        param_pairs = named_parameters_by_unit(model, ut, uid)
        unit_params = group_param_list(param_pairs)
        if args.proxy == "grad_norm":
            s = proxy_grad_norm(model, unit_params, proxy_batches, args.device)
        else:
            s = proxy_linear_approx(model, unit_params, proxy_batches, args.device, seed=args.calib_seed)
        rows.append({"unit": f"{ut}:{uid}", "unit_type": ut, "unit_id": uid, "proxy": args.proxy, "proxy_score": s})

    proxy_df = pd.DataFrame(rows).sort_values("proxy_score", ascending=False).reset_index(drop=True)
    proxy_df["proxy_rank"] = np.arange(1, len(proxy_df) + 1)
    proxy_df.to_csv(os.path.join(out_dir, "proxy_scores.csv"), index=False)

    # ---------------- Coarse-to-Fine (optional) ----------------
    final_units = base_units
    if args.coarse_to_fine:
        # take top groups from coarse stage; if base is block-level, refine those block ids
        # rule: refine only blocks appearing in top 4 of coarse stage (excluding embedding)
        top_blocks = proxy_df[proxy_df["unit_type"].isin(["block"])].head(4)["unit_id"].tolist()
        fine_spec = expand_units_for_gpt2(parse_units(args.fine_units), model.config.n_layer)
        fine_spec = [(ut, uid) for (ut, uid) in fine_spec if uid in top_blocks]
        if len(fine_spec) > 0:
            final_units = fine_spec
        else:
            final_units = base_units

    # ---------------- Calibration (optional) ----------------
    calib_df = None
    if args.calibrate:
        # select top-M from proxy among final_units
        allowed = set([f"{ut}:{uid}" for ut, uid in final_units])
        cand = proxy_df[proxy_df["unit"].isin(list(allowed))].copy()
        cand = cand.sort_values("proxy_score", ascending=False).head(args.calib_top_m)

        calib_rows = []
        for _, r in cand.iterrows():
            ut, uid = r["unit_type"], int(r["unit_id"])
            param_pairs = named_parameters_by_unit(model, ut, uid)
            dp = calibrate_delta_ppl(
                model, param_pairs, calib_batches, args.device,
                args.calib_perturb_type, args.calib_epsilon, seed=args.calib_seed
            )
            calib_rows.append({
                "unit": f"{ut}:{uid}",
                "unit_type": ut,
                "unit_id": uid,
                "calib_metric": "delta_ppl",
                "calib_score": float(dp),
                "calib_perturb_type": args.calib_perturb_type,
                "calib_epsilon": args.calib_epsilon
            })
        calib_df = pd.DataFrame(calib_rows).sort_values("calib_score", ascending=False).reset_index(drop=True)
        calib_df["calib_rank"] = np.arange(1, len(calib_df) + 1)
        calib_df.to_csv(os.path.join(out_dir, "calib_scores.csv"), index=False)

    # ---------------- Fusion & Final ranking ----------------
    # Use rank-based fusion for robustness: smaller rank = better
    # Convert proxy_rank to "goodness" so higher is better:
    # goodness = -rank
    final = proxy_df.copy()
    if args.calibrate and calib_df is not None and len(calib_df) > 0:
        calib_map = {u: int(rk) for u, rk in zip(calib_df["unit"].tolist(), calib_df["calib_rank"].tolist())}
        # If unit not calibrated, set calib_rank to large number
        max_rank = int(final["proxy_rank"].max()) + args.calib_top_m + 10
        final["calib_rank"] = final["unit"].map(lambda u: calib_map.get(u, max_rank))
        alpha = float(args.fusion_alpha)
        final["fused_score"] = -(alpha * final["proxy_rank"] + (1.0 - alpha) * final["calib_rank"])
    else:
        final["calib_rank"] = np.nan
        final["fused_score"] = -final["proxy_rank"].astype(float)

    final = final.sort_values("fused_score", ascending=False).reset_index(drop=True)
    final["final_rank"] = np.arange(1, len(final) + 1)
    final.to_csv(os.path.join(out_dir, "final_rank.csv"), index=False)

    # ---------------- Compare with truth (optional) ----------------
    metrics = {"exp_name": args.exp_name, "proxy": args.proxy, "coarse_to_fine": args.coarse_to_fine,
               "calibrate": args.calibrate, "fusion_alpha": args.fusion_alpha}

    if args.truth_csv is not None and os.path.exists(args.truth_csv):
        truth = pd.read_csv(args.truth_csv)

        # filter truth
        truth = truth[(truth["epsilon"] == args.truth_epsilon) & (truth["perturb_type"] == args.truth_perturb_type)].copy()
        truth["unit"] = truth["unit_type"].astype(str) + ":" + truth["unit_id"].astype(int).astype(str)

        # aggregate
        if args.truth_metric == "delta_ppl":
            tv = truth.groupby("unit")[args.truth_metric].mean().to_dict()
            # higher delta_ppl => more sensitive
        else:
            tv = truth.groupby("unit")[args.truth_metric].mean().to_dict()
            # higher flip rate => more sensitive

        # align
        common = [u for u in final["unit"].tolist() if u in tv]
        if len(common) >= 5:
            pred_scores = final.set_index("unit").loc[common]["fused_score"].values.astype(np.float64)
            true_scores = np.array([tv[u] for u in common], dtype=np.float64)

            metrics["spearman"] = spearman_corr(pred_scores, true_scores)

            # Recall@K, NDCG@K
            k_list = [int(x.strip()) for x in args.k_list.split(",") if x.strip()]
            # define true top by sorting tv
            true_sorted = sorted(common, key=lambda u: tv[u], reverse=True)
            pred_sorted = final["unit"].tolist()

            for k in k_list:
                true_top = set(true_sorted[:k])
                pred_top = set(pred_sorted[:k])
                metrics[f"recall@{k}"] = float(len(true_top & pred_top) / max(1, len(true_top)))

                # relevance for NDCG: use normalized true score rank-based relevance
                # map highest to rel=1, rest 0 is also fine; use continuous score here:
                # rels = {u: float(tv[u]) for u in common}
                # metrics[f"ndcg@{k}"] = float(ndcg_at_k(pred_sorted, rels, k))

                # define true top by sorting tv
                true_sorted = sorted(common, key=lambda u: tv[u], reverse=True)
                pred_sorted = final["unit"].tolist()

                for k in k_list:
                    true_top = set(true_sorted[:k])
                    pred_top = set(pred_sorted[:k])
                    metrics[f"recall@{k}"] = float(len(true_top & pred_top) / max(1, len(true_top)))

                    # NDCG relevance: rank-based, non-negative
                    rels = {}
                    for i, u in enumerate(true_sorted[:k]):
                        rels[u] = float(k - i)  # top has rel=k, next rel=k-1, ..., rel=1
                    # all other units implicitly rel=0
                    metrics[f"ndcg@{k}"] = float(ndcg_at_k(pred_sorted, rels, k))

        else:
            metrics["warning"] = "Too few common units between final and truth to compute stable metrics."

    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"[OK] wrote logs to: {out_dir}")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""
3A-1:仅Proxy（梯度范围）
python scripts/run_locator.py \
  --exp_name exp3A_proxy_gradnorm \
  --subset_path data/wikitext2_val1000_gpt2.pt \
  --model_name /data/home/scvj317/llm_sensitivity/models/gpt2_small\
  --units "embedding:0,block:0-11" \
  --proxy grad_norm \
  --max_batches 20 \
  --batch_size 8 \
  --truth_csv logs/expA_layer_rank/results.csv \
  --truth_metric delta_ppl \
  --truth_epsilon 1e-4 \
  --truth_perturb_type additive

3A-2：Proxy（一阶线性近似）
python scripts/run_locator.py \
  --exp_name exp3A_proxy_linear \
  --subset_path data/wikitext2_val1000_gpt2.pt \
  --model_name /data/home/scvj317/llm_sensitivity/models/gpt2_small\
  --units "embedding:0,block:0-11" \
  --proxy linear \
  --max_batches 20 \
  --batch_size 8 \
  --truth_csv results/expA_layer_rank/results.csv \
  --truth_metric delta_ppl \
  --truth_epsilon 1e-4 \
  --truth_perturb_type additive

Exp-3B：轻量性（预算曲线）
# 预算较大
python scripts/run_locator.py \
  --exp_name exp3B_budget_big \
  --subset_path data/wikitext2_val1000_gpt2.pt \
  --model_name /data/home/scvj317/llm_sensitivity/models/gpt2_small\
  --units "embedding:0,block:0-11" \
  --proxy grad_norm \
  --max_batches 40 \
  --batch_size 8 \
  --calibrate --calib_top_m 8 --calib_epsilon 1e-4 --calib_perturb_type additive \
  --truth_csv results/expA_layer_rank/metrics.csv --truth_metric delta_ppl --truth_epsilon 1e-4 --truth_perturb_type additive

# 预算较小
python scripts/run_locator.py \
  --exp_name exp3B_budget_small \
  --subset_path data/wikitext2_val1000_gpt2.pt \
  --model_name /data/home/scvj317/llm_sensitivity/models/gpt2_small\
  --units "embedding:0,block:0-11" \
  --proxy grad_norm \
  --max_batches 10 \
  --batch_size 8 \
  --calibrate --calib_top_m 4 --calib_epsilon 1e-4 --calib_perturb_type additive \
  --truth_csv results/expA_layer_rank/metrics.csv --truth_metric delta_ppl --truth_epsilon 1e-4 --truth_perturb_type additive


Exp-3C：Coarse-to-Fine（粗到细）
python scripts/run_locator.py \
  --exp_name exp3C_coarse_to_fine \
  --subset_path data/wikitext2_val1000_gpt2.pt \
  --model_name /data/home/scvj317/llm_sensitivity/models/gpt2_small\
  --units "embedding:0,block:0-11" \
  --proxy grad_norm \
  --max_batches 20 \
  --batch_size 8 \
  --coarse_to_fine \
  --fine_units "block_attn:0-11,block_ffn:0-11"

python scripts/run_locator.py \
  --exp_name exp3C_stageB_fine_attn_ffn_eval \
  --subset_path data/wikitext2_val1000_gpt2.pt \
  --model_name /data/home/scvj317/llm_sensitivity/models/gpt2_small \
  --units "block_attn:0;1;2;11,block_ffn:0;1;2;11" \
  --proxy grad_norm \
  --max_batches 20 \
  --batch_size 8 \
  --truth_csv results/expE_attn_ffn/metrics.csv \
  --truth_metric delta_ppl \
  --truth_epsilon 1e-4 \
  --truth_perturb_type additive


Exp-3D：可迁移性（跨数据/子集）
python scripts/run_locator.py \
  --exp_name exp3D_transfer_val200 \
  --subset_path data/wikitext2_val200_gpt2.pt \
  --model_name /data/home/scvj317/llm_sensitivity/models/gpt2_small\
  --units "embedding:0,block:0-11" \
  --proxy grad_norm \
  --max_batches 20 \
  --batch_size 8 \
  --truth_csv results/expA_layer_rank/results.csv \
  --truth_metric delta_ppl \
  --truth_epsilon 1e-4 \
  --truth_perturb_type additive

3E-2：有校准（少量真实扰动校准）
python scripts/run_locator.py \
  --exp_name exp3E_with_calib \
  --subset_path data/wikitext2_val1000_gpt2.pt \
  --model_name /data/home/scvj317/llm_sensitivity/models/gpt2_small\
  --units "embedding:0,block:0-11" \
  --proxy grad_norm \
  --max_batches 20 \
  --batch_size 8 \
  --calibrate \
  --calib_top_m 6 \
  --calib_perturb_type additive \
  --calib_epsilon 1e-4 \
  --fusion_alpha 0.5 \
  --truth_csv results/expA_layer_rank/metrics.csv \
  --truth_metric delta_ppl \
  --truth_epsilon 1e-4 \
  --truth_perturb_type additive

3E-3：改变融合系数（看最优 alpha）
# 更信 proxy
python scripts/run_locator.py \
  --exp_name exp3E_with_calib_alpha8_proxy \
  --subset_path data/wikitext2_val1000_gpt2.pt \
  --model_name /data/home/scvj317/llm_sensitivity/models/gpt2_small\
  --units "embedding:0,block:0-11" \
  --proxy grad_norm \
  --max_batches 20 \
  --batch_size 8 \
  --calibrate \
  --calib_top_m 6 \
  --calib_perturb_type additive \
  --calib_epsilon 1e-4 \
  --fusion_alpha 0.8 \
  --truth_csv results/expA_layer_rank/metrics.csv \
  --truth_metric delta_ppl \
  --truth_epsilon 1e-4 \
  --truth_perturb_type additive

# 更信 calib
python scripts/run_locator.py \
  --exp_name exp3E_with_calib_alpha2_calib \
  --subset_path data/wikitext2_val1000_gpt2.pt \
  --model_name /data/home/scvj317/llm_sensitivity/models/gpt2_small\
  --units "embedding:0,block:0-11" \
  --proxy grad_norm \
  --max_batches 20 \
  --batch_size 8 \
  --calibrate \
  --calib_top_m 6 \
  --calib_perturb_type additive \
  --calib_epsilon 1e-4 \
  --fusion_alpha 0.2 \
  --truth_csv results/expA_layer_rank/metrics.csv \
  --truth_metric delta_ppl \
  --truth_epsilon 1e-4 \
  --truth_perturb_type additive


"""

#python scripts/run_locator.py \
#  --exp_name exp3A_proxy_gradnorm \
#  --subset_path data/wikitext2_val1000_gpt2.pt \
#  --model_name /data/home/scvj317/llm_sensitivity/models/gpt2_small\
#  --units "embedding:0,block:0-11" \
#  --proxy grad_norm \
#  --max_batches 20 \
#  --batch_size 8 \
#  --truth_csv results/expA_layer_rank/metrics.csv \
#  --truth_metric delta_ppl \
#  --truth_epsilon 1e-4 \
#  --truth_perturb_type additive

#python scripts/run_locator.py \
#  --exp_name exp3A_proxy_linear \
#  --subset_path data/wikitext2_val1000_gpt2.pt \
#  --model_name /data/home/scvj317/llm_sensitivity/models/gpt2_small\
#  --units "embedding:0,block:0-11" \
#  --proxy linear \
#  --max_batches 20 \
#  --batch_size 8 \
#  --truth_csv results/expA_layer_rank/metrics.csv \
#  --truth_metric delta_ppl \
#  --truth_epsilon 1e-4 \
#  --truth_perturb_type additive

#python scripts/run_locator.py \
#  --exp_name exp3B_budget_big \
#  --subset_path data/wikitext2_val1000_gpt2.pt \
#  --model_name /data/home/scvj317/llm_sensitivity/models/gpt2_small\
#  --units "embedding:0,block:0-11" \
#  --proxy grad_norm \
#  --max_batches 40 \
#  --batch_size 8 \
#  --calibrate --calib_top_m 8 --calib_epsilon 1e-4 --calib_perturb_type additive \
#  --truth_csv results/expA_layer_rank/metrics.csv --truth_metric delta_ppl --truth_epsilon 1e-4 --truth_perturb_type additive

## 预算较小
#python scripts/run_locator.py \
#  --exp_name exp3B_budget_small \
#  --subset_path data/wikitext2_val1000_gpt2.pt \
#  --model_name /data/home/scvj317/llm_sensitivity/models/gpt2_small\
#  --units "embedding:0,block:0-11" \
#  --proxy grad_norm \
#  --max_batches 10 \
#  --batch_size 8 \
#  --calibrate --calib_top_m 4 --calib_epsilon 1e-4 --calib_perturb_type additive \
#  --truth_csv results/expA_layer_rank/metrics.csv --truth_metric delta_ppl --truth_epsilon 1e-4 --truth_perturb_type additive

#python scripts/run_locator.py \
#  --exp_name exp3C_coarse_to_fine_fine_eval \
#  --subset_path data/wikitext2_val1000_gpt2.pt \
#  --model_name /data/home/scvj317/llm_sensitivity/models/gpt2_small \
#  --units "embedding:0,block:0-11" \
#  --proxy grad_norm \
#  --max_batches 20 \
#  --batch_size 8 \
#  --coarse_to_fine \
#  --fine_units "block_attn:0-11,block_ffn:0-11" \
#  --truth_csv results/expE_attn_ffn/metrics.csv \
#  --truth_metric delta_ppl \
#  --truth_epsilon 1e-4 \
#  --truth_perturb_type additive

#python scripts/run_locator.py \
#  --exp_name exp3C_stageB_fine_attn_ffn_eval \
#  --subset_path data/wikitext2_val1000_gpt2.pt \
#  --model_name /data/home/scvj317/llm_sensitivity/models/gpt2_small \
#  --units "block_attn:0;1;2;11,block_ffn:0;1;2;11" \
#  --proxy grad_norm \
#  --max_batches 20 \
#  --batch_size 8 \
#  --truth_csv results/expE_attn_ffn/metrics.csv \
#  --truth_metric delta_ppl \
#  --truth_epsilon 1e-4 \
#  --truth_perturb_type additive

#python scripts/run_locator.py \
#  --exp_name exp3D_transfer_val200_ref \
#  --subset_path data/wikitext2_val200_gpt2.pt \
#  --model_name /data/home/scvj317/llm_sensitivity/models/gpt2_small \
#  --units "embedding:0,block:0-11" \
#  --proxy grad_norm \
#  --max_batches 20 \
#  --batch_size 8 \
#  --truth_csv results/expA_layer_rank/metrics.csv \
#  --truth_metric delta_ppl \
#  --truth_epsilon 1e-4 \
#  --truth_perturb_type additive


#python scripts/run_locator.py \
#  --exp_name exp3D_transfer_val1000_ref \
#  --subset_path data/wikitext2_val1000_gpt2.pt \
#  --model_name /data/home/scvj317/llm_sensitivity/models/gpt2_small \
#  --units "embedding:0,block:0-11" \
#  --proxy grad_norm \
#  --max_batches 20 \
#  --batch_size 8 \
#  --truth_csv results/expA_layer_rank/metrics.csv \
#  --truth_metric delta_ppl \
#  --truth_epsilon 1e-4 \
#  --truth_perturb_type additive


#python scripts/run_locator.py \
#  --exp_name exp3E_with_calib \
#  --subset_path data/wikitext2_val1000_gpt2.pt \
#  --model_name /data/home/scvj317/llm_sensitivity/models/gpt2_small\
#  --units "embedding:0,block:0-11" \
#  --proxy grad_norm \
#  --max_batches 20 \
#  --batch_size 8 \
#  --calibrate \
#  --calib_top_m 6 \
#  --calib_perturb_type additive \
#  --calib_epsilon 1e-4 \
#  --fusion_alpha 0.5 \
#  --truth_csv results/expA_layer_rank/metrics.csv \
#  --truth_metric delta_ppl \
#  --truth_epsilon 1e-4 \
#  --truth_perturb_type additive

#python scripts/run_locator.py \
#  --exp_name exp3E_with_calib_alpha8_proxy \
#  --subset_path data/wikitext2_val1000_gpt2.pt \
#  --model_name /data/home/scvj317/llm_sensitivity/models/gpt2_small\
#  --units "embedding:0,block:0-11" \
#  --proxy grad_norm \
#  --max_batches 20 \
#  --batch_size 8 \
#  --calibrate \
#  --calib_top_m 6 \
#  --calib_perturb_type additive \
#  --calib_epsilon 1e-4 \
#  --fusion_alpha 0.8 \
#  --truth_csv results/expA_layer_rank/metrics.csv \
#  --truth_metric delta_ppl \
#  --truth_epsilon 1e-4 \
#  --truth_perturb_type additive

#python scripts/run_locator.py \
#  --exp_name exp3E_with_calib_alpha2_calib \
#  --subset_path data/wikitext2_val1000_gpt2.pt \
#  --model_name /data/home/scvj317/llm_sensitivity/models/gpt2_small\
#  --units "embedding:0,block:0-11" \
#  --proxy grad_norm \
#  --max_batches 20 \
#  --batch_size 8 \
#  --calibrate \
#  --calib_top_m 6 \
#  --calib_perturb_type additive \
#  --calib_epsilon 1e-4 \
#  --fusion_alpha 0.2 \
#  --truth_csv results/expA_layer_rank/metrics.csv \
#  --truth_metric delta_ppl \
#  --truth_epsilon 1e-4 \
#  --truth_perturb_type additive