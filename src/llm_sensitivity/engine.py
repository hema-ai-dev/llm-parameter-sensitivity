"""GPT-2 grouping, masked token metrics, shared gradients and perturbations."""
from contextlib import contextmanager
import math
import random
import time
import torch
import torch.nn.functional as F
from .ranking import canonical_unit


def seed_all(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_units(spec, n_layer):
    result = []
    for item in spec.split(","):
        kind, _, ids = item.strip().partition(":")
        if kind == "embedding" and ids in {"", "-1", "0", "all"}:
            candidates = ["embedding:0"]
        else:
            if kind not in {"block", "block_attn", "block_ffn"}:
                raise ValueError(f"Invalid unit spec: {item}")
            values = []
            for part in ids.split(";"):
                if part == "all":
                    values.extend(range(n_layer))
                elif "-" in part:
                    lo, hi = map(int, part.split("-"))
                    if hi < lo:
                        raise ValueError(f"Reversed range: {item}")
                    values.extend(range(lo, hi+1))
                else:
                    values.append(int(part))
            if any(i < 0 or i >= n_layer for i in values):
                raise ValueError(f"Layer out of range: {item}")
            candidates = [f"{kind}:{i}" for i in values]
        for unit in candidates:
            if unit not in result:
                result.append(unit)
    if not result:
        raise ValueError("No units selected")
    return result


def unit_parameters(model, unit):
    kind, idx = canonical_unit(unit).split(":")
    if kind == "embedding":
        module_params = [model.transformer.wte.weight, model.transformer.wpe.weight]
    else:
        block = model.transformer.h[int(idx)]
        module = {"block": block, "block_attn": block.attn, "block_ffn": block.mlp}[kind]
        module_params = list(module.parameters())
    return list({id(p): p for p in module_params}.values())


def batches(payload, batch_size, limit=None):
    ids, mask = payload["input_ids"], payload["attention_mask"]
    if batch_size < 1 or ids.ndim != 2 or ids.shape != mask.shape or not len(ids):
        raise ValueError("Expected nonempty matching [N,T] tensors and positive batch size")
    if not torch.all((mask == 0) | (mask == 1)):
        raise ValueError("attention_mask must contain only 0 and 1")
    if torch.any(mask[:, 1:] > mask[:, :-1]):
        raise ValueError("Use right padding with a contiguous valid prefix")
    if torch.any(mask.sum(dim=1) < 2):
        raise ValueError("Each example needs at least two valid tokens")
    if limit is not None and limit < 1:
        raise ValueError("max_batches must be positive")
    return [{"input_ids": ids[i:i+batch_size], "attention_mask": mask[i:i+batch_size]}
            for j, i in enumerate(range(0, len(ids), batch_size)) if limit is None or j < limit]


def to_device(batch, model):
    device = next(model.parameters()).device
    return {k: v.to(device) for k, v in batch.items()}


def token_nll(logits, ids, mask):
    valid = mask[:, 1:].bool() & mask[:, :-1].bool()
    losses = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                             ids[:, 1:].reshape(-1), reduction="none").reshape_as(valid)
    return losses.masked_select(valid).sum(), int(valid.sum().item())


def synchronize(model):
    if next(model.parameters()).is_cuda:
        torch.cuda.synchronize()


@torch.no_grad()
def evaluate(model, data):
    model.eval()
    total, count, predictions = 0.0, 0, []
    for batch in data:
        batch = to_device(batch, model)
        logits = model(**batch).logits
        nll, n = token_nll(logits, batch["input_ids"], batch["attention_mask"])
        total += nll.item()
        count += n
        predictions.append(logits[:, :-1].argmax(-1).cpu())
    if not count:
        raise ValueError("No valid next-token labels")
    return {"nll": total/count, "ppl": math.exp(total/count), "tokens": count,
            "predictions": predictions}


@contextmanager
def perturbed(model, unit, perturb_type, epsilon, seed):
    if perturb_type not in {"additive", "scaling"} or epsilon < 0:
        raise ValueError("Invalid perturbation")
    params = unit_parameters(model, unit)
    backups = [p.detach().clone() for p in params]
    generator = torch.Generator(device=params[0].device).manual_seed(seed)
    try:
        with torch.no_grad():
            for p in params:
                noise = torch.randn(p.shape, generator=generator, device=p.device, dtype=p.dtype)
                if perturb_type == "additive":
                    p.add_(epsilon*noise)
                else:
                    p.mul_(1 + epsilon*noise)
        yield
    finally:
        with torch.no_grad():
            for p, backup in zip(params, backups):
                p.copy_(backup)


def perturbation_rows(model, data, units, perturb_type, epsilon, runs=5, seed=10000):
    if runs < 1:
        raise ValueError("runs must be positive")
    synchronize(model)
    started = time.perf_counter()
    base = evaluate(model, data)
    rows = []
    for unit in units:
        for run in range(runs):
            with perturbed(model, unit, perturb_type, epsilon, seed+run):
                measured = evaluate(model, data)
            flips = sum(int(((a != b) & batch["attention_mask"][:, 1:].bool()).sum())
                        for a, b, batch in zip(base["predictions"], measured["predictions"], data))
            kind, idx = unit.split(":")
            rows.append({"unit_type": kind, "unit_id": int(idx), "perturb_type": perturb_type,
                         "epsilon": epsilon, "run_id": run, "seed": seed+run,
                         "baseline_ppl": base["ppl"], "perturbed_ppl": measured["ppl"],
                         "delta_ppl": measured["ppl"]-base["ppl"],
                         "delta_nll": measured["nll"]-base["nll"],
                         "top1_flip_rate": flips/base["tokens"], "valid_tokens": base["tokens"]})
    synchronize(model)
    return rows, {"seconds": time.perf_counter()-started,
                  "forward_batches": len(data)*(1+len(units)*runs), "backward_batches": 0}


def proxy_scores(model, data, units):
    """One backward per batch shared by all groups; token-weighted mean norm."""
    model.eval()
    groups = {u: unit_parameters(model, u) for u in units}
    sums, count = {u: 0.0 for u in units}, 0
    synchronize(model)
    started = time.perf_counter()
    for batch in data:
        model.zero_grad(set_to_none=True)
        batch = to_device(batch, model)
        logits = model(**batch).logits
        nll, n = token_nll(logits, batch["input_ids"], batch["attention_mask"])
        (nll/n).backward()
        for unit, params in groups.items():
            g2 = sum(float(p.grad.detach().float().square().sum()) for p in params if p.grad is not None)
            sums[unit] += math.sqrt(g2)*n
        count += n
    model.zero_grad(set_to_none=True)
    synchronize(model)
    return {u: sums[u]/count for u in units}, {"seconds": time.perf_counter()-started,
            "forward_batches": len(data), "backward_batches": len(data), "valid_tokens": count}


def locate(model, data, units, coarse_to_fine=False, top_blocks=4, calibrate=0,
           alpha=0.5, epsilon=1e-4, perturb_type="additive", runs=3, seed=20000):
    from .ranking import fuse_scores
    if top_blocks < 1 or calibrate < 0 or not 0 <= alpha <= 1:
        raise ValueError("Invalid locator budget or alpha")
    coarse, cost = proxy_scores(model, data, units)
    candidates, proxy, costs = units, coarse, {"coarse_proxy": cost}
    if coarse_to_fine:
        selected = sorted((u for u in coarse if u.startswith("block:")),
                          key=lambda u: (-coarse[u], u))[:top_blocks]
        if not selected:
            raise ValueError("coarse-to-fine requires block units")
        candidates = [f"{kind}:{u.split(':')[1]}" for u in selected
                      for kind in ("block_attn", "block_ffn")]
        proxy, costs["fine_proxy"] = proxy_scores(model, data, candidates)
    calibrated = {}
    if calibrate:
        selected = sorted(proxy, key=lambda u: (-proxy[u], u))[:calibrate]
        rows, costs["calibration"] = perturbation_rows(model, data, selected, perturb_type, epsilon, runs, seed)
        calibrated = {u: sum(r["delta_ppl"] for r in rows if f"{r['unit_type']}:{r['unit_id']}" == u)/runs
                      for u in selected}
    scores = fuse_scores(proxy, calibrated, alpha)
    rows = [{"unit": u, "proxy_score": proxy[u], "calib_score": calibrated.get(u),
             "fused_score": scores[u], "final_rank": i+1}
            for i, u in enumerate(sorted(scores, key=lambda u: (-scores[u], u)))]
    return rows, {"costs": costs, "coarse_scores": coarse,
                  "candidate_units": candidates, "calibration_metric": "signed delta_ppl mean"}
