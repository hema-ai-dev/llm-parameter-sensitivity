# Experiment Index

This file explains each experiment group under `results/`, to be read alongside the main `README.md`.

## expA / expB / expE: sensitivity ground truth

- expA_layer_rank: block-level sensitivity ranking (embedding + blocks 0-11), epsilon=1e-4, averaged over 5 random perturbations. Outputs `metrics.csv` with `delta_ppl`, `top1_flip_rate`, `js_divergence_topk`.
- expB_eps_sweep: perturbation-strength sweep (1e-5 ~ 1e-3), observing how sensitivity metrics change with epsilon.
- expE_attn_ffn: fine-grained sensitivity (attention sub-layer / FFN sub-layer).

## exp3A ~ exp3E: proxy ranking method

- exp3A: grad-norm vs linear-approx proxies, coarse-grained (13 units), compared against ground truth. Figures fig_3_1, fig_3_2.
- exp3B: calibration budget ablation (Small / Big), effect of calibration sample count on ranking quality. Figures fig_3_3, fig_3_4.
- exp3C: coarse-to-fine ranking. Figures fig_3_6, fig_3_7.
- exp3D: cross-subset transfer (val1000 / val200), stability of ranking across subsets. Figures fig_3_8, fig_3_9, fig_3_10.
- exp3E: fusion-alpha sweep (weight between proxy and calibration). Figure fig_3_5.

## exp4_3: freezing verification

Freeze 50% of parameters then fine-tune, comparing three strategies:

- exp4_3_full_train: no freeze (baseline)
- exp4_3_random_frozen: random freeze
- exp4_3_sensitive_frozen: freeze the most sensitive parameters

Each directory's `summary.json` records `eval_loss` / `eval_ppl` and `trainable_ratio`.

## Other

- gpt2_hessian_trace_all_layers.json: per-layer Hessian trace estimates (PyHessian), supporting the choice of gradient-norm as a proxy.
