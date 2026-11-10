# scripts/build_wikitext2_subset.py
import os
import argparse
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=r"D:\computer\4\bishe\LLM\data\wikitext2_val200_gpt2.pt")
    parser.add_argument("--n_samples", type=int, default=200)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--model_name", type=str, default="gpt2")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
    # 过滤空行
    texts = [t for t in ds["text"] if isinstance(t, str) and t.strip()]
    texts = texts[:args.n_samples]

    tok = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    enc = tok(
        texts,
        truncation=True,
        max_length=args.max_length,
        padding="max_length",
        return_tensors="pt",
    )

    payload = {
        "model_name": args.model_name,
        "n_samples": len(texts),
        "max_length": args.max_length,
        "input_ids": enc["input_ids"],          # [N, T]
        "attention_mask": enc["attention_mask"] # [N, T]
    }
    torch.save(payload, args.out)
    print(f"Saved tokenized subset: {args.out}")
    print(f"N={payload['n_samples']}, T={args.max_length}, model={args.model_name}")

if __name__ == "__main__":
    main()
