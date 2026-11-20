# Method and metrics

**English** | [简体中文](METHOD.zh-CN.md)

## Parameter groups and perturbations

The implementation targets Hugging Face GPT-2: `wte/wpe`, `h[i]`, `attn`, and `mlp`. Embeddings include token and position embeddings. A block group includes all parameters in that block; attention and FFN groups contain only their respective submodules. LayerNorm is not a separate fine-grained candidate, so fine-grained groups do not completely partition block parameters.

GPT-2 ties token embeddings and output-head weights. Perturbing token embeddings also changes the output projection; the embedding effect cannot be attributed exclusively to input representations. Group size affects gradient norms and the total energy of absolute Gaussian perturbations. Scores are not normalized by parameter count and describe group-level responses rather than per-parameter importance.

Additive perturbation uses `theta' = theta + epsilon * N(0, I)`; multiplicative perturbation uses `theta' = theta * (1 + epsilon * N(0, I))`. Each configuration is repeated with multiple seeds. Parameters are restored in a `finally` block after every perturbation; dropout is disabled and no training updates are performed. CLI seeds start at 10000 for baseline perturbations and 20000 for calibration, avoiding direct reuse of reference perturbation directions.

## Data and performance measurements

Nonempty WikiText-2 source indices are shuffled with a fixed seed. Text is tokenized, truncated, and right-padded; examples with fewer than two valid tokens are excluded. Source indices, dataset fingerprint, and a subset-file hash are saved. Different subsets may overlap; cross-data experiments should check source indices and use independent splits or data sources.

A next-token target contributes to loss only if both adjacent input and target positions are valid: `mask[:, :-1] & mask[:, 1:]`. Genuine EOS tokens count; padding is identified by `attention_mask`. Perplexity is the exponential of mean NLL over **all valid tokens**, not the arithmetic mean of batch perplexities.

Measurements include signed ΔPPL, ΔNLL, and the Top-1 prediction flip rate at valid positions. Signed means explicitly preserve the historical thesis reference definition; they are not the only possible definition of sensitivity. Symmetric zero-mean perturbations can cancel. An absolute-response or alternative definition needs a newly generated, clearly named baseline.

The original Top-K JS approximation had duplicate-support and aggregation issues. The refactored implementation does not emit JS rather than carry forward an unchecked definition.

## Gradient proxy and calibration

Gradients remain enabled in evaluation mode. Each batch performs one backward pass; L2 gradient norms are then aggregated for every group and averaged with valid-token weights. This removes repeated backward passes per group. Practical speed advantages still require real-device comparisons at comparable ranking quality and budgets.

Coarse-to-fine mode selects the highest-scoring blocks, recomputes attention/FFN proxy scores inside them, and calibrates the top M candidates. Calibration defaults to three repeats in the Python API and five in the CLI; configurations record the choice. Calibration scores are mean signed ΔPPL across repeats.

Rank fusion uses `-(alpha * proxy_rank + (1-alpha) * calibration_rank)`. Tied scores use average ranks. Uncalibrated units receive calibration rank `candidate_count + calibrated_count + 10`, retaining the original candidate-prioritization policy. This favors previously selected candidates and cannot recover regions already missed by screening. With calibration enabled, alpha=1 uses only proxy ranks and alpha=0 only calibration ranks.

## Ranking evaluation

- Identifiers are normalized. By default, predicted and reference sets must match exactly; a mismatch raises an error.
- Coarse-to-fine mode explicitly permits a candidate subset. Recall/NDCG use the full reference universe of matching unit types, so unscreened units cannot count as hits. Spearman is conditional on selected units, named `spearman_selected`, and must not be interpreted as global agreement.
- Spearman averages tied ranks; correlation with a constant vector is null.
- Top-K reference and prediction ties are broken by canonical unit name; this policy is recorded. When K exceeds reference size, recall uses the actual reference size as its denominator.
- NDCG uses full-universe average ranks as fixed nonnegative relevance, with linear gain `rel/log2(position+1)`. Relevance does not change with K. Historical code instead used Top-K-specific exponential gain, so absolute values are not directly comparable.

## Cost recording

Each stage records device-synchronized elapsed seconds and forward/backward batch counts. Subset hashes, example counts, software versions, and device information are also saved. Stage timing excludes model downloading/loading. Peak memory, repeated timing distributions, and speed comparisons at matched ranking quality have not been established.
