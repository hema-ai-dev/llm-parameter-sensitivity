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

from datasets import load_from_disk
from transformers import (
    AutoTokenizer,
    GPT2LMHeadModel,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed,
)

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

    # 4.3 只支持 embedding/block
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
        return ranked_units[-freeze_n:]  # bottom = least sensitive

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
        raise ValueError(f"Unsupported unit type for 4.3 freezing: {ut}")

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
# Dataset prep (from disk, no hub)
# -------------------------

def build_from_disk(
    dataset_disk_path: str,
    tokenizer,
    split: str,
    n_samples: int,
    max_length: int,
    seed: int,
):
    """
    dataset_disk_path 指向你截图里的目录：
      /data/home/scvj317/llm_sensitivity/data/wikitext2
    其中应该包含 dataset_dict.json + train/validation/test
    """
    if not os.path.exists(dataset_disk_path):
        raise FileNotFoundError(f"dataset_disk_path not found: {dataset_disk_path}")

    dsdict = load_from_disk(dataset_disk_path)
    if split not in dsdict:
        raise KeyError(f"Split '{split}' not found in loaded dataset. Available: {list(dsdict.keys())}")

    ds = dsdict[split]
    if "text" not in ds.column_names:
        raise KeyError(f"Column 'text' not found. Available columns: {ds.column_names}")

    texts = [t for t in ds["text"] if isinstance(t, str) and t.strip()]
    if len(texts) == 0:
        raise RuntimeError(f"No valid texts in split={split}.")

    rng = np.random.RandomState(seed)
    n_samples = min(int(n_samples), len(texts))
    idx = rng.permutation(len(texts))[:n_samples]
    texts = [texts[i] for i in idx.tolist()]

    enc = tokenizer(
        texts,
        truncation=True,
        max_length=int(max_length),
        padding="max_length",
        return_tensors="pt",
    )

    class _PTDataset(torch.utils.data.Dataset):
        def __init__(self, encodings):
            self.enc = encodings
            self.n = encodings["input_ids"].size(0)
        def __len__(self):
            return self.n
        def __getitem__(self, i):
            return {k: v[i] for k, v in self.enc.items()}

    return _PTDataset(enc)

# -------------------------
# Main
# -------------------------
import inspect

def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--exp_name", type=str, required=True)
    ap.add_argument("--out_root", type=str, default="results/exp4_3")

    ap.add_argument("--model_name", type=str, required=True)
    ap.add_argument("--local_files_only", action="store_true", help="Force offline model/tokenizer loading.")

    ap.add_argument("--rank_csv", type=str, required=True)
    ap.add_argument("--freeze_ratio", type=float, default=0.5)
    ap.add_argument("--strategy", type=str, choices=["none", "sensitive_frozen", "random_frozen"], required=True)

    # 关键：直接从你落盘的 datasets 目录读（不是 HF cache）
    ap.add_argument("--dataset_disk_path", type=str, default="/data/home/scvj317/llm_sensitivity/data/wikitext2")

    ap.add_argument("--train_samples", type=int, default=2000)
    ap.add_argument("--eval_samples", type=int, default=500)
    ap.add_argument("--max_length", type=int, default=128)

    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--learning_rate", type=float, default=5e-5)
    ap.add_argument("--num_train_epochs", type=float, default=1.0)
    ap.add_argument("--per_device_train_batch_size", type=int, default=2)
    ap.add_argument("--per_device_eval_batch_size", type=int, default=2)
    ap.add_argument("--gradient_accumulation_steps", type=int, default=8)
    ap.add_argument("--warmup_steps", type=int, default=0)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--logging_steps", type=int, default=20)
    ap.add_argument("--eval_steps", type=int, default=100)
    ap.add_argument("--save_steps", type=int, default=0)

    args = ap.parse_args()

    set_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    out_dir = os.path.join(args.out_root, args.exp_name)
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(out_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)

    try:
        # 强制离线（防止 transformers 试图联网）
        if args.local_files_only:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"

        tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True, local_files_only=args.local_files_only)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = GPT2LMHeadModel.from_pretrained(args.model_name, local_files_only=args.local_files_only)

        ranked_units = load_rank_csv(args.rank_csv)
        freeze_units = pick_freeze_units(ranked_units, args.freeze_ratio, args.seed, args.strategy)
        apply_freeze_strategy(model, freeze_units)

        total_params = count_total_params(model)
        trainable_params = count_trainable_params(model)

        # 从 disk 直接加载数据集（彻底绕开 hub/cache）
        train_ds = build_from_disk(
            dataset_disk_path=args.dataset_disk_path,
            tokenizer=tokenizer,
            split="train",
            n_samples=args.train_samples,
            max_length=args.max_length,
            seed=args.seed,
        )
        eval_ds = build_from_disk(
            dataset_disk_path=args.dataset_disk_path,
            tokenizer=tokenizer,
            split="validation",
            n_samples=args.eval_samples,
            max_length=args.max_length,
            seed=args.seed,
        )

        data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

        ta_kwargs = dict(
            output_dir=out_dir,
            overwrite_output_dir=True,
            report_to=[],
            num_train_epochs=args.num_train_epochs,
            learning_rate=args.learning_rate,
            per_device_train_batch_size=args.per_device_train_batch_size,
            per_device_eval_batch_size=args.per_device_eval_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            warmup_steps=args.warmup_steps,
            weight_decay=args.weight_decay,
            logging_steps=args.logging_steps,
            save_steps=args.save_steps,
            save_total_limit=1,
            fp16=torch.cuda.is_available(),
            dataloader_num_workers=2,
        )

        sig = inspect.signature(TrainingArguments.__init__)
        params = sig.parameters

        if "evaluation_strategy" in params:
            ta_kwargs["evaluation_strategy"] = "steps"
            ta_kwargs["eval_steps"] = args.eval_steps
        elif "eval_strategy" in params:
            ta_kwargs["eval_strategy"] = "steps"
            ta_kwargs["eval_steps"] = args.eval_steps
        else:
            # 最保守：只设置 do_eval 与 eval_steps（如果存在）
            if "do_eval" in params:
                ta_kwargs["do_eval"] = True
            if "eval_steps" in params:
                ta_kwargs["eval_steps"] = args.eval_steps
            # 某些版本用 logging_steps 控制评估频率（没有 eval_steps）
            # 我们至少确保能 train 完并在最后 evaluate
            # Trainer.evaluate() 仍然可用

        training_args = TrainingArguments(**ta_kwargs)


        # training_args = TrainingArguments(
        #     output_dir=out_dir,
        #     overwrite_output_dir=True,
        #     report_to=[],
        #     num_train_epochs=args.num_train_epochs,
        #     learning_rate=args.learning_rate,
        #     per_device_train_batch_size=args.per_device_train_batch_size,
        #     per_device_eval_batch_size=args.per_device_eval_batch_size,
        #     gradient_accumulation_steps=args.gradient_accumulation_steps,
        #     warmup_steps=args.warmup_steps,
        #     weight_decay=args.weight_decay,
        #     # evaluation_strategy="steps",
        #     # eval_steps=args.eval_steps,
        #     logging_steps=args.logging_steps,
        #     save_steps=args.save_steps,
        #     save_total_limit=1,
        #     fp16=torch.cuda.is_available(),
        #     dataloader_num_workers=2,
        # )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            data_collator=data_collator,
            tokenizer=tokenizer,
        )

        t0 = time.time()
        train_result = trainer.train()
        t1 = time.time()

        eval_metrics = trainer.evaluate()
        eval_loss = float(eval_metrics.get("eval_loss", float("nan")))
        eval_ppl = float(math.exp(min(20.0, eval_loss))) if not math.isnan(eval_loss) else float("nan")

        summary = {
            "exp_name": args.exp_name,
            "strategy": args.strategy,
            "freeze_ratio": float(args.freeze_ratio),
            "seed": int(args.seed),

            "train_samples": int(args.train_samples),
            "eval_samples": int(args.eval_samples),
            "max_length": int(args.max_length),

            "lr": float(args.learning_rate),
            "epochs": float(args.num_train_epochs),
            "batch_train": int(args.per_device_train_batch_size),
            "batch_eval": int(args.per_device_eval_batch_size),
            "grad_accum": int(args.gradient_accumulation_steps),

            "total_params": int(total_params),
            "trainable_params": int(trainable_params),
            "trainable_ratio": float(trainable_params / max(1, total_params)),

            "frozen_units": freeze_units,

            "train_runtime_sec": float(t1 - t0),
            "eval_loss": eval_loss,
            "eval_ppl": eval_ppl,
        }

        with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        merged = {}
        merged.update(train_result.metrics)
        merged.update(eval_metrics)
        with open(os.path.join(out_dir, "trainer_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(merged, f, indent=2, ensure_ascii=False)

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



"""
python scripts/run_freeze_exp4_3.py \
  --exp_name exp4_3_full_train \
  --out_root results/exp4_3 \
  --model_name /data/home/scvj317/llm_sensitivity/models/gpt2_small \
  --rank_csv results/exp3A_proxy_gradnorm/final_rank.csv \
  --strategy none \
  --freeze_ratio 0.5 \
  --train_samples 2000 \
  --eval_samples 500 \
  --max_length 128 \
  --seed 0

python scripts/run_freeze_exp4_3.py \
  --exp_name exp4_3_sensitive_frozen_r50 \
  --out_root results/exp4_3 \
  --model_name /data/home/scvj317/llm_sensitivity/models/gpt2_small \
  --rank_csv results/exp3A_proxy_gradnorm/final_rank.csv \
  --strategy sensitive_frozen \
  --freeze_ratio 0.5 \
  --train_samples 2000 \
  --eval_samples 500 \
  --max_length 128 \
  --seed 0

python scripts/run_freeze_exp4_3.py \
  --exp_name exp4_3_random_frozen_r50_seed0 \
  --out_root results/exp4_3 \
  --model_name /data/home/scvj317/llm_sensitivity/models/gpt2_small \
  --rank_csv results/exp3A_proxy_gradnorm/final_rank.csv \
  --strategy random_frozen \
  --freeze_ratio 0.5 \
  --train_samples 2000 \
  --eval_samples 500 \
  --max_length 128 \
  --seed 0

"""