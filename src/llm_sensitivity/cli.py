"""Small command line entry points; historical analysis requires only Python."""
import argparse
import csv
import hashlib
import json
import platform
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from .ranking import canonical_unit, evaluate_ranking


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        raise ValueError("Cannot write empty CSV")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def truth_scores(path, metric="delta_ppl", epsilon=1e-4, perturb_type="additive", kinds=None):
    groups = defaultdict(list)
    for row in read_csv(path):
        if float(row["epsilon"]) != epsilon or row["perturb_type"] != perturb_type:
            continue
        if kinds and row["unit_type"] not in kinds:
            continue
        unit = canonical_unit(f"{row['unit_type']}:{row['unit_id']}")
        groups[unit].append(float(row[metric]))
    if not groups:
        raise ValueError("No truth rows match the requested configuration")
    return {u: mean(v) for u, v in groups.items()}, groups


def analyze(args):
    root, out = Path(args.input), Path(args.out)
    truth_path = root/"expA_layer_rank/metrics.csv"
    truth, groups = truth_scores(truth_path)
    write_csv(out/"truth_summary.csv", [{"unit": u, "delta_ppl_mean": mean(groups[u]),
                "delta_ppl_std": stdev(groups[u]), "n_runs": len(groups[u])}
                for u in sorted(truth, key=lambda u: (-truth[u], u))])
    summary = []
    for name in ["exp3A_proxy_gradnorm", "exp3A_proxy_linear", "exp3E_with_calib_alpha2_calib",
                 "exp3E_with_calib", "exp3E_with_calib_alpha8_proxy"]:
        path = root/name/"final_rank.csv"
        rows = read_csv(path)
        scores = {canonical_unit(r["unit"]): float(r["fused_score"]) for r in rows}
        metrics = evaluate_ranking(scores, truth)
        metrics.update({"experiment": name, "status": "historical ranks re-evaluated; no model rerun",
                        "truth_metric": "signed delta_ppl mean", "truth_sha256": file_hash(truth_path),
                        "rank_sha256": file_hash(path)})
        write_json(out/f"{name}.json", metrics)
        summary.append({"experiment": name, "spearman": metrics["spearman_selected"],
                        **{k: metrics[k] for k in ["recall@3", "recall@5", "recall@8", "ndcg@3", "ndcg@5", "ndcg@8"]}})
    write_csv(out/"comparison.csv", summary)
    headers = list(summary[0])
    lines = ["# Historical ranking reanalysis", "", "**English** | [简体中文](README.zh-CN.md)", "",
             "Saved rankings are re-evaluated without rerunning the model. NDCG uses linear gain from full-universe average ranks and is not directly comparable with the thesis values.", "",
             "| "+" | ".join(headers)+" |", "| "+" | ".join(["---"]*len(headers))+" |"]
    for row in summary:
        lines.append("| "+" | ".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in row.values())+" |")
    (out/"README.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    chinese = ["# 历史排序统一口径复算", "", "[English](README.md) | **简体中文**", "",
               "仅重算已有排序；没有重新运行模型。NDCG采用全候选平均秩的线性增益，与原论文数值不可直接比较。", "", *lines[6:]]
    (out/"README.zh-CN.md").write_text("\n".join(chinese)+"\n", encoding="utf-8")
    print(f"Re-evaluated {len(summary)} historical rankings -> {out}")


def prepare(args):
    import random
    import torch
    from datasets import load_dataset
    from transformers import AutoTokenizer
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split=args.split)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=args.local_files_only)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    indices = [i for i, t in enumerate(ds["text"]) if isinstance(t, str) and t.strip()]
    random.Random(args.seed).shuffle(indices)
    selected, ids, masks = [], [], []
    for i in indices:
        enc = tokenizer(ds[i]["text"], truncation=True, max_length=args.max_length,
                        padding="max_length", return_tensors="pt")
        if int(enc["attention_mask"].sum()) < 2:
            continue
        ids.append(enc["input_ids"])
        masks.append(enc["attention_mask"])
        selected.append(i)
        if len(ids) == args.samples:
            break
    if len(ids) != args.samples:
        raise ValueError("Not enough valid examples")
    payload = {"input_ids": torch.cat(ids), "attention_mask": torch.cat(masks),
               "metadata": {"dataset": "wikitext-2-raw-v1", "split": args.split, "model": args.model,
                            "max_length": args.max_length, "seed": args.seed,
                            "source_indices": selected, "dataset_fingerprint": ds._fingerprint}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.out)
    write_json(str(args.out)+".json", {**payload["metadata"], "sha256": file_hash(args.out)})
    print(f"Prepared {len(ids)} examples -> {args.out}")


def model_and_data(args):
    import torch
    from transformers import GPT2LMHeadModel
    from .engine import seed_all, batches
    seed_all(args.seed)
    model = GPT2LMHeadModel.from_pretrained(args.model, local_files_only=args.local_files_only)
    device = args.device if args.device != "auto" else "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    payload = torch.load(args.subset, map_location="cpu", weights_only=True)
    data = batches(payload, args.batch_size, args.max_batches)
    return model, payload, data


def run(args):
    import torch
    import transformers
    from .engine import parse_units, perturbation_rows, locate
    model, payload, data = model_and_data(args)
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Output directory must be empty; preserve each run separately")
    out.mkdir(parents=True, exist_ok=True)
    units = parse_units(args.units, model.config.n_layer)
    if args.command == "baseline":
        rows, info = perturbation_rows(model, data, units, args.perturb_type, args.epsilon, args.runs, args.seed)
        write_csv(out/"metrics.csv", rows)
    else:
        rows, info = locate(model, data, units, args.coarse_to_fine, args.top_blocks,
                            args.calibrate, args.alpha, args.epsilon, args.perturb_type, args.runs, args.seed)
        write_csv(out/"final_rank.csv", rows)
        if args.truth:
            kinds = {r["unit"].split(":")[0] for r in rows}
            truth, _ = truth_scores(args.truth, epsilon=args.epsilon, perturb_type=args.perturb_type, kinds=kinds)
            metrics = evaluate_ranking({r["unit"]: r["fused_score"] for r in rows}, truth,
                                       allow_partial=args.coarse_to_fine)
            metrics["truth_sha256"] = file_hash(args.truth)
            write_json(out/"evaluation.json", metrics)
    info.update({"config": vars(args), "python": platform.python_version(), "torch": torch.__version__,
                 "transformers": transformers.__version__, "device": str(next(model.parameters()).device),
                 "cuda_device": torch.cuda.get_device_name() if next(model.parameters()).is_cuda else None,
                 "subset_sha256": file_hash(args.subset), "subset_metadata": payload.get("metadata"),
                 "examples_used": sum(len(b["input_ids"]) for b in data),
                 "model_config": model.config.to_dict(), "model_commit": getattr(model.config, "_commit_hash", None)})
    write_json(out/"run.json", info)
    print(f"Saved {args.command} -> {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    a = subs.add_parser("analyze-history", help="Re-evaluate archived ranks without torch")
    a.add_argument("--input", default="results/historical")
    a.add_argument("--out", default="runs/history")
    p = subs.add_parser("prepare", help="Download/tokenize a seeded WikiText-2 subset")
    p.add_argument("--model", default="openai-community/gpt2")
    p.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    p.add_argument("--samples", type=int, default=1000)
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="data/validation.pt")
    p.add_argument("--local-files-only", action="store_true", help="Tokenizer only; dataset uses datasets cache")
    for name in ["baseline", "locate"]:
        p = subs.add_parser(name)
        p.add_argument("--model", default="openai-community/gpt2")
        p.add_argument("--subset", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--units", default="embedding,block:all")
        p.add_argument("--device", default="auto")
        p.add_argument("--batch-size", type=int, default=2)
        p.add_argument("--max-batches", type=int)
        p.add_argument("--epsilon", type=float, default=1e-4)
        p.add_argument("--perturb-type", choices=["additive", "scaling"], default="additive")
        p.add_argument("--runs", type=int, default=5)
        p.add_argument("--seed", type=int, default=10000 if name == "baseline" else 20000)
        p.add_argument("--local-files-only", action="store_true")
        if name == "locate":
            p.add_argument("--coarse-to-fine", action="store_true")
            p.add_argument("--top-blocks", type=int, default=4)
            p.add_argument("--calibrate", type=int, default=0, help="Number of candidate units to perturb")
            p.add_argument("--alpha", type=float, default=0.5)
            p.add_argument("--truth")
    args = parser.parse_args()
    if args.command == "prepare" and (args.samples < 1 or args.max_length < 2):
        parser.error("samples must be positive and max-length >= 2")
    if args.command == "analyze-history":
        analyze(args)
    elif args.command == "prepare":
        prepare(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
