#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import math
import time
import argparse
import random
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets import load_from_disk
from transformers import AutoTokenizer, GPT2LMHeadModel, set_seed

# -------------------------
# Helpers: units & ranking
# -------------------------

def parse_unit_str(u: str) -> Tuple[str, int]:
    ut, uid = u.split(":")
    return ut.strip(), int(uid.strip())

def load_rank_csv(rank_csv: str) -> List[str]:
    import pandas as pd
    if not os.path.exists(rank_csv):
        raise FileNotFoundError(f"rank_csv not found: {rank_csv}")

    df = pd.read_csv(rank_csv)
    if "unit" not in df.columns:
        if {"unit_type", "unit_id"}.issubset(df.columns):
            df["unit"] = df["unit_type"].astype(str) + ":" + df["unit_id"].astype(int).astype(str)
        else:
            raise ValueError("final_rank.csv must contain 'unit' or ('unit_type','unit_id').")

    if "final_rank" in df.columns:
        df = df.sort_values("final_rank", ascending=True)

    units = df["unit"].astype(str).tolist()
    filtered = []
    for u in units:
        ut, _ = parse_unit_str(u)
        if ut in ("embedding", "block"):
            filtered.append(u)

    if len(filtered) == 0:
        raise RuntimeError("No valid units (embedding/block) found in rank_csv.")
    return filtered

def pick_freeze_units(ranked_units: List[str], freeze_ratio: float, seed: int, strategy: str) -> List[str]:
    if strategy == "none":
        return []

    n = len(ranked_units)
    freeze_n = int(round(n * float(freeze_ratio)))
    freeze_n = max(0, min(n, freeze_n))
    if freeze_n == 0:
        return []

    if strategy == "sensitive_frozen":
        return ranked_units[-freeze_n:]  # bottom part

    if strategy == "random_frozen":
        rng = random.Random(seed)
        idx = list(range(n))
        rng.shuffle(idx)
        chosen = idx[:freeze_n]
        return [ranked_units[i] for i in chosen]

    raise ValueError(f"Unknown strategy: {strategy}")

# -------------------------
# Freezing logic for GPT-2
# -------------------------

def freeze_unit(model: GPT2LMHeadModel, unit: str):
    ut, uid = parse_unit_str(unit)
    if ut == "embedding":
        for name, p in model.named_parameters():
            if name.startswith("transformer.wte.") or name.startswith("transformer.wpe."):
                p.requires_grad = False
    elif ut == "block":
        prefix = f"transformer.h.{uid}."
        for name, p in model.named_parameters():
            if name.startswith(prefix):
                p.requires_grad = False
    else:
        raise ValueError(f"Unsupported unit type: {ut}")

def apply_freeze_strategy(model: GPT2LMHeadModel, freeze_units: List[str]):
    for p in model.parameters():
        p.requires_grad = True
    for u in freeze_units:
        freeze_unit(model, u)

def count_trainable_params(model: GPT2LMHeadModel) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def count_total_params(model: GPT2LMHeadModel) -> int:
    return sum(p.numel() for p in model.parameters())

# -------------------------
# Dataset from disk (no hub)
# -------------------------

def sample_texts_from_disk(dataset_disk_path: str, split: str, n_samples: int, seed: int) -> List[str]:
    if not os.path.exists(dataset_disk_path):
        raise FileNotFoundError(f"dataset_disk_path not found: {dataset_disk_path}")

    dsdict = load_from_disk(dataset_disk_path)
    if split not in dsdict:
        raise KeyError(f"Split '{split}' not in dataset. Available: {list(dsdict.keys())}")

    ds = dsdict[split]
    if "text" not in ds.column_names:
        raise KeyError(f"Column 'text' not found. Available: {ds.column_names}")

    texts = [t for t in ds["text"] if isinstance(t, str) and t.strip()]
    if len(texts) == 0:
        raise RuntimeError(f"No valid texts in split={split}.")

    rng = np.random.RandomState(seed)
    n_samples = min(int(n_samples), len(texts))
    idx = rng.permutation(len(texts))[:n_samples]
    return [texts[i] for i in idx.tolist()]

def tokenize_texts(tokenizer, texts: List[str], max_length: int):
    enc = tokenizer(
        texts,
        truncation=True,
        max_length=int(max_length),
        padding="max_length",
        return_tensors="pt",
    )
    return enc["input_ids"], enc["attention_mask"]

class PTDataset(torch.utils.data.Dataset):
    def __init__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        self.input_ids = input_ids
        self.attention_mask = attention_mask
    def __len__(self):
        return self.input_ids.size(0)
    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
        }

# -------------------------
# Train / Eval loops
# -------------------------

@torch.no_grad()
def eval_loss(model, loader, device) -> float:
    model.eval()
    losses = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attn = batch["attention_mask"].to(device)
        out = model(input_ids=input_ids, attention_mask=attn, labels=input_ids)
        losses.append(float(out.loss.detach().cpu().item()))
    return float(np.mean(losses)) if losses else float("nan")

def train_one_epoch(model, loader, optimizer, device, grad_accum: int, fp16: bool):
    model.train()
    scaler = torch.cuda.amp.GradScaler(enabled=fp16)

    optimizer.zero_grad(set_to_none=True)
    step = 0
    total_loss = 0.0
    seen = 0

    for i, batch in enumerate(loader):
        input_ids = batch["input_ids"].to(device)
        attn = batch["attention_mask"].to(device)

        with torch.cuda.amp.autocast(enabled=fp16):
            out = model(input_ids=input_ids, attention_mask=attn, labels=input_ids)
            loss = out.loss / max(1, grad_accum)

        scaler.scale(loss).backward()

        total_loss += float(loss.detach().cpu().item()) * max(1, grad_accum)
        seen += 1

        if (i + 1) % grad_accum == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            step += 1

    return {
        "train_steps": step,
        "train_loss": total_loss / max(1, seen),
    }

def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--exp_name", type=str, required=True)
    ap.add_argument("--out_root", type=str, default="results/exp4_3")

    ap.add_argument("--model_name", type=str, required=True)
    ap.add_argument("--local_files_only", action="store_true")

    ap.add_argument("--rank_csv", type=str, required=True)
    ap.add_argument("--freeze_ratio", type=float, default=0.5)
    ap.add_argument("--strategy", type=str, choices=["none", "sensitive_frozen", "random_frozen"], required=True)

    ap.add_argument("--dataset_disk_path", type=str, default="/data/home/scvj317/llm_sensitivity/data/wikitext2")
    ap.add_argument("--train_samples", type=int, default=2000)
    ap.add_argument("--eval_samples", type=int, default=500)
    ap.add_argument("--max_length", type=int, default=128)

    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--learning_rate", type=float, default=5e-5)
    ap.add_argument("--num_train_epochs", type=int, default=1)
    ap.add_argument("--per_device_train_batch_size", type=int, default=2)
    ap.add_argument("--per_device_eval_batch_size", type=int, default=2)
    ap.add_argument("--gradient_accumulation_steps", type=int, default=8)
    ap.add_argument("--num_workers", type=int, default=2)

    args = ap.parse_args()

    set_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    out_dir = os.path.join(args.out_root, args.exp_name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)

    try:
        if args.local_files_only:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"

        device = "cuda" if torch.cuda.is_available() else "cpu"
        fp16 = torch.cuda.is_available()

        tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True, local_files_only=args.local_files_only)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = GPT2LMHeadModel.from_pretrained(args.model_name, local_files_only=args.local_files_only)
        model.to(device)

        ranked_units = load_rank_csv(args.rank_csv)
        freeze_units = pick_freeze_units(ranked_units, args.freeze_ratio, args.seed, args.strategy)
        apply_freeze_strategy(model, freeze_units)

        total_params = count_total_params(model)
        trainable_params = count_trainable_params(model)

        # Prepare data
        train_texts = sample_texts_from_disk(args.dataset_disk_path, "train", args.train_samples, args.seed)
        eval_texts = sample_texts_from_disk(args.dataset_disk_path, "validation", args.eval_samples, args.seed)

        train_ids, train_attn = tokenize_texts(tokenizer, train_texts, args.max_length)
        eval_ids, eval_attn = tokenize_texts(tokenizer, eval_texts, args.max_length)

        train_ds = PTDataset(train_ids, train_attn)
        eval_ds = PTDataset(eval_ids, eval_attn)

        train_loader = DataLoader(
            train_ds,
            batch_size=args.per_device_train_batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        eval_loader = DataLoader(
            eval_ds,
            batch_size=args.per_device_eval_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.learning_rate
        )

        t0 = time.time()
        train_logs = {}
        for ep in range(args.num_train_epochs):
            ep_logs = train_one_epoch(
                model, train_loader, optimizer, device,
                grad_accum=args.gradient_accumulation_steps,
                fp16=fp16
            )
            train_logs[f"epoch_{ep+1}"] = ep_logs

        eval_l = eval_loss(model, eval_loader, device)
        t1 = time.time()

        eval_ppl = float(math.exp(min(20.0, eval_l))) if not math.isnan(eval_l) else float("nan")

        summary = {
            "exp_name": args.exp_name,
            "strategy": args.strategy,
            "freeze_ratio": float(args.freeze_ratio),
            "seed": int(args.seed),

            "train_samples": int(args.train_samples),
            "eval_samples": int(args.eval_samples),
            "max_length": int(args.max_length),

            "lr": float(args.learning_rate),
            "epochs": int(args.num_train_epochs),
            "batch_train": int(args.per_device_train_batch_size),
            "batch_eval": int(args.per_device_eval_batch_size),
            "grad_accum": int(args.gradient_accumulation_steps),

            "total_params": int(total_params),
            "trainable_params": int(trainable_params),
            "trainable_ratio": float(trainable_params / max(1, total_params)),

            "frozen_units": freeze_units,

            "train_runtime_sec": float(t1 - t0),
            "eval_loss": float(eval_l),
            "eval_ppl": float(eval_ppl),

            "train_logs": train_logs,
        }

        with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print("[OK] wrote:", out_dir)
        print(json.dumps(
            {k: summary[k] for k in ["strategy", "freeze_ratio", "trainable_ratio", "eval_ppl", "eval_loss", "train_runtime_sec"]},
            indent=2,
            ensure_ascii=False
        ))

    except Exception as e:
        err = {"error_type": type(e).__name__, "error_msg": str(e)}
        with open(os.path.join(out_dir, "error.json"), "w", encoding="utf-8") as f:
            json.dump(err, f, indent=2, ensure_ascii=False)
        print("[ERROR] See:", os.path.join(out_dir, "error.json"))
        raise


if __name__ == "__main__":
    main()

