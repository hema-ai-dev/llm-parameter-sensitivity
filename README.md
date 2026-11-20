# LLM Parameter Sensitivity

**English** | [简体中文](README.zh-CN.md)

**Parameter perturbation and gradient-based sensitivity analysis for GPT-2.** This project organizes Ma He's undergraduate thesis experiments on how small changes to structural parameter groups affect model predictions, and whether gradient proxies with limited perturbation calibration can reduce the cost of locating sensitive groups.

The repository includes a refactored implementation, archived measurements, consistently re-evaluated historical rankings, and an offline tiny-GPT-2 validation workflow. The main research setting is **GPT-2 Small and WikiText-2**.

> **Result status:** Historical measurements and re-evaluated rankings are distinct from validation of the refactored implementation. The available results do not establish that calibration consistently outperforms proxy-only ranking. This release organizes existing undergraduate research; rerunning the entire thesis is outside its scope.

[Method](docs/METHOD.md) · [Results and limitations](docs/RESULTS.md) · [Validation](docs/VALIDATION.md) · [Thesis background](docs/THESIS.md)

## Research workflow

```mermaid
flowchart LR
    A[Fixed validation subset] --> B[Structural parameter groups]
    B --> C[Exhaustive perturbation baseline]
    B --> D[Shared gradient proxy scoring]
    D --> E[Attention and FFN scoring in candidate blocks]
    E --> F[Limited perturbation calibration]
    F --> G[Rank fusion]
    C --> H[Evaluation over an explicit candidate universe]
    G --> H
```

- **Perturbations:** additive Gaussian noise and elementwise multiplicative noise, applied to one group at a time.
- **Groups:** embeddings, Transformer blocks, attention modules, and FFNs. Embeddings use `embedding:0`.
- **Measurements:** valid-token mean NLL, perplexity, signed ΔPPL, ΔNLL, and the Top-1 prediction flip rate.
- **Localization:** gradient-norm screening, optional fine-grained scoring, limited perturbation calibration, and rank fusion.

## What the existing results show

![Re-evaluated historical rankings](docs/figures/historical_comparison.png)

This table re-evaluates saved `final_rank.csv` scores against the same **13-unit** reference ranking, defined by mean signed ΔPPL. Spearman uses average ranks for tied scores; Top-K ties are broken by canonical unit name. These are historical-ranking evaluations, not new model experiments with the corrected implementation.

| Historical setting | Spearman | Recall@3 | Recall@5 |
| --- | ---: | ---: | ---: |
| Gradient-norm proxy | 0.659 | 0.667 | 1.000 |
| Linear proxy | 0.643 | 0.667 | 0.800 |
| Calibration α=0.2 | 0.412 | 0.333 | 0.800 |
| Calibration α=0.5 | 0.626 | 0.333 | 0.800 |
| Calibration α=0.8 | 0.613 | 0.667 | 1.000 |

Calibration introduces ranking trade-offs; these results do not demonstrate a general advantage. See the [reanalysis files](results/reanalysis/README.md) for full metrics, input hashes, and the metric definition.

![Variability in historical perturbation measurements](docs/figures/historical_variability.png)

At ε=1e-4, several groups have mean signed ΔPPL smaller than the standard deviation across repeats. Error bars show **sample standard deviation**, not confidence intervals. The mean ranking should not automatically be treated as reliable ground truth for parameter importance.

## Quick start

Use an isolated Python environment; Python 3.11 or 3.12 is recommended. Run these commands from the repository root in PowerShell or a typical Unix shell. See [Validation](docs/VALIDATION.md) for environments actually tested.

### Re-evaluate historical rankings

No GPU, PyTorch installation, model download, or WikiText download is needed.

```sh
python -m pip install -e .
python -m llm_sensitivity.cli analyze-history --out runs/history
python -m unittest discover -s tests -p test_ranking.py -v
```

To regenerate the figures, install `python -m pip install -e ".[plots]"` and run `python scripts/plot_history.py`. The plotting script reads the committed `results/reanalysis` directory; re-evaluate into that directory first to refresh its data.

### Validate the model workflow

Install CPU PyTorch followed by the experiment dependencies. CUDA users should select the appropriate build using the [official PyTorch instructions](https://pytorch.org/get-started/locally/).

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[experiments]"
python -m unittest discover -s tests -v
python scripts/smoke_test.py --out runs/smoke
```

The smoke test uses a randomly initialized two-layer GPT-2 and artificial tokens. It exercises the full fine-grained perturbation baseline, coarse-to-fine scoring, calibration, and full-universe recall evaluation. It downloads no model and validates execution rather than language-model quality.

### Run GPT-2 / WikiText-2 experiments

The first run requires network access to download the model and dataset. Pretrained weights and caches are not distributed here.

```sh
python -m llm_sensitivity.cli prepare --samples 1000 --max-length 128 --seed 42 --out data/validation.pt
python -m llm_sensitivity.cli baseline --subset data/validation.pt --out runs/baseline --units "embedding,block:all" --runs 5
python -m llm_sensitivity.cli locate --subset data/validation.pt --out runs/proxy --truth runs/baseline/metrics.csv --max-batches 20
python -m llm_sensitivity.cli locate --subset data/validation.pt --out runs/calibrated --truth runs/baseline/metrics.csv --max-batches 20 --calibrate 6 --alpha 0.5
```

For end-to-end fine-grained evaluation, generate a baseline over **all** fine-grained units so recall also accounts for units missed during screening:

```sh
python -m llm_sensitivity.cli baseline --subset data/validation.pt --out runs/fine-baseline --units "block_attn:all,block_ffn:all" --runs 5
python -m llm_sensitivity.cli locate --subset data/validation.pt --out runs/fine-calibrated --truth runs/fine-baseline/metrics.csv --max-batches 20 --coarse-to-fine --top-blocks 4 --calibrate 6
```

Use `--model path/to/local-checkpoint --local-files-only` for local weights. Once the subset is prepared, `baseline` and `locate` can run offline. For `prepare`, `--local-files-only` controls only the tokenizer; dataset-cache offline behavior is controlled separately by `datasets` settings.

Real-data experiments may take substantially longer than the smoke test. Start with `--max-batches 2 --runs 1` to check execution, and do not present that small check as a thesis result. Record sample budgets for the locator and reference baseline. Each run requires an empty output directory to preserve previous records.

## Repository layout

```text
src/llm_sensitivity/   Grouping, perturbations, gradient proxy, ranking, and CLI
scripts/              Offline GPT-2 validation and historical plotting
tests/                Padding, PPL, restoration, shared gradients, and ranking checks
results/historical/   Selected original experiment records and provenance hashes
results/reanalysis/   Consistent re-evaluation, separate from historical metrics
docs/                 Method, limitations, validation, and thesis background
```

The main documentation is in English. Each main page links to its corresponding Simplified Chinese version.

## Implementation scope and optional extensions

The refactored implementation retains group perturbations and gradient-norm proxies while correcting loss masking, evaluation alignment, dropout control, and fine-grained output. See the [change record](docs/CHANGES.md). The current CLI does not include a freezing-training entry point; historical freezing results remain exploratory records.

Optional future work includes new real-data comparisons, additional seeds and sample repeats, cost measurements, and other model families or datasets. These are not requirements for presenting the existing undergraduate project. Cross-model generalization and universal speedups are not established.

## Attribution and material scope

Thesis author: **Ma He (马赫)**. Original university records, student identifiers, review forms, signatures, other students' materials, third-party paper copies, and pretrained weights are excluded. See the [thesis background](docs/THESIS.md).

Models, datasets, and dependencies remain subject to their respective terms. No open-source license has been selected on the author's behalf; see [RIGHTS.md](RIGHTS.md).
