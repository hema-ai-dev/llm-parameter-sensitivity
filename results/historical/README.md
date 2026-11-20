# Historical thesis experiment files

**English** | [简体中文](README.zh-CN.md)

These measurements predate the refactor and are not rerun results from current code. Original numerical values are retained, machine-path fields/columns are removed, and text is UTF-8. `manifest.json` records relative source paths, original/exported SHA-256 hashes, and transformations.

- `expA_layer_rank`: explicit embedding/block perturbation measurements.
- `expB_eps_sweep`: perturbation-magnitude sweep.
- `expE_attn_ffn`: attention/FFN perturbation measurements.
- `exp3A` through `exp3E`: historical proxy, budget, fine-grained, subset, and calibration rankings/metrics.
- `exp4_3`: historical freezing-training summaries, retained as exploratory records.

The mapping between historical configurations and source versions is incomplete. Original metrics may differ from the current evaluation definition; see [results and limitations](../../docs/RESULTS.md). Reanalysis used by the main README is in the adjacent `reanalysis` directory.
