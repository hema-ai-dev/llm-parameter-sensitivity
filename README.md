# Parameter Sensitivity Analysis of Large Language Models

A parameter-perturbation study that quantifies how much each parameter unit in GPT-2 affects model output, together with a lightweight method for locating the most sensitive parameters without exhaustive search.

Independent research project, positioned on the question that underlies model compression and parameter-efficient fine-tuning (LoRA, freezing): **which parameters actually matter, and can we find them cheaply?**

## TL;DR

Using gradient norm as a proxy, the true parameter-sensitivity ranking is approximated at a Spearman correlation of 0.66 and recall@5 of 0.8~1.0, without perturbing every parameter. A freezing experiment confirms the ranking: freezing the sensitive half hurts more than random freezing (PPL 8.03 vs 7.92).

## Method

Three steps:

1. Sensitivity ground truth. Perturb each parameter unit slightly and use the resulting change in perplexity (delta-PPL) and top-1 flip rate as the true sensitivity labels.
2. Proxy ranking. Estimate each unit's sensitivity with gradient norm or a linear approximation, avoiding exhaustive per-parameter search.
3. Verification. Freeze different fractions of parameters by rank, then fine-tune and compare PPL. Freezing sensitive parameters should degrade the model more than random freezing.

Perturbation types include additive and scaling; unit granularity ranges from full blocks down to attention and FFN sub-layers.

## Results

Correlation between proxy ranking and true sensitivity (exp3A, coarse-grained, 13 units):

| Method | Spearman | recall@3 | recall@5 | recall@8 |
|---|---|---|---|---|
| Grad-norm proxy | 0.659 | 0.667 | 1.0 | 0.75 |
| Linear-approx proxy | 0.643 | 0.667 | 0.8 | 0.875 |

Freezing experiment (exp4_3, freeze 50% of parameters, fine-tune 1 epoch):

| Strategy | Trainable ratio | Eval PPL |
|---|---|---|
| Full training (no freeze) | 100% | 7.64 |
| Random freeze | 65.8% | 7.92 |
| Freeze sensitive | 65.8% | 8.03 |

As expected, freezing the most sensitive half degrades the model the most.

## Repository layout

```
llm-parameter-sensitivity/
├── README.md
├── requirements.txt / requirements.lock.txt
├── scripts/
│   ├── run_sensitivity.py        # ground truth: per-unit perturbation + delta-PPL / top-1 flip
│   ├── run_sensitivity1.py       # ground truth variant (quantile / std reports)
│   ├── run_locator.py            # proxy ranking: grad-norm / linear + calibration + coarse-to-fine
│   ├── run_freeze_exp4_3_torch.py# freezing verification
│   ├── build_wikitext2_subset.py # dataset subset builder
│   └── plotting/                 # figure scripts
├── data/                         # Wikitext-2 validation subsets (1000 / 200 samples)
├── results/                      # all experiment outputs (metrics csv/json + figures)
└── figures/                      # result figures (fig_3_x / fig_4_5)
```

## Reproduction

Requires Python 3.10+, mainly PyTorch + transformers + datasets. Pinned versions are in `requirements.lock.txt`.

Core pipeline (roughly 20~30 s per experiment on a GPU):

```bash
# 1. Ground truth: additive perturbation on embedding + 12 blocks
python scripts/run_sensitivity.py \
  --exp_name expA_layer_rank \
  --model_name gpt2 \
  --subset_path data/wikitext2_val1000_gpt2.pt \
  --units "embedding,block:0-11" \
  --perturb_types additive \
  --epsilons 1e-4

# 2. Proxy ranking: grad-norm, compared against the ground-truth ranking above
python scripts/run_locator.py \
  --exp_name exp3A_proxy_gradnorm \
  --model_name gpt2 \
  --subset_path data/wikitext2_val1000_gpt2.pt \
  --units "embedding:0,block:0-11" \
  --proxy grad_norm \
  --truth_csv results/expA_layer_rank/metrics.csv \
  --truth_metric delta_ppl

# 3. Freezing verification: sensitive / random / none
python scripts/run_freeze_exp4_3_torch.py \
  --exp_name exp4_3_sensitive_frozen \
  --model_name gpt2 \
  --rank_csv results/exp3A_proxy_gradnorm/final_rank.csv \
  --strategy sensitive_frozen \
  --freeze_ratio 0.5
```

Note: `run_sensitivity.py` and `run_locator.py` load the `gpt2` weights from HuggingFace by default. To run fully offline, pass `--local_files_only` (and point `--model_name` to a local checkpoint directory).

## Limitations

- Validated on GPT-2 (124M) only; not extended to larger models.
- Proxy-ranking Spearman correlation sits at 0.5~0.66, i.e. mid-tier, still short of exactly reproducing the true ranking.
- Fine-grained (sub-layer) proxy correlation degrades markedly (negative for exp3C), so coarse-grained ranking is more reliable.

These point to natural next steps: scale to larger models, improve the proxy, and add more rigorous statistical tests.
