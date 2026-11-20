# LLM Parameter Sensitivity

This project organizes Ma He's undergraduate thesis experiments on GPT-2 parameter sensitivity. It includes structural perturbations, masked next-token measurements, shared gradient-norm proxies, coarse-to-fine candidate selection and limited perturbation calibration.

The implementation targets Hugging Face GPT-2. The principal research setting is GPT-2 Small with WikiText-2; claims about other model families or general efficiency gains are not established.

The scope of this release is to organize existing undergraduate research materials and correct clear implementation errors. Rerunning the entire thesis or adding models and datasets is optional future research, not a requirement for this archival presentation.

Historical measurements are preserved separately from their re-evaluated rankings. Re-evaluation normalizes embedding identifiers, aligns evaluation universes and handles tied ranks. It is not a rerun of the language-model experiments. The available results do not establish that calibration consistently outperforms proxy-only ranking.

The refactored implementation corrects padding loss, corpus-level perplexity aggregation, shared backward computation, dropout control, fine-grained output and partial-candidate evaluation. Numerical regression tests and an offline, randomly initialized tiny GPT-2 smoke test validate execution. Their exact execution status is documented in [VALIDATION.md](VALIDATION.md).

From the repository root:

```sh
python -m pip install -e .
python -m llm_sensitivity.cli analyze-history --out runs/history
```

For model experiments, install PyTorch for your platform and `python -m pip install -e ".[experiments]"`. See the main [README](../README.md) for the complete workflow.

Original university records, personal student identifiers, signatures, third-party student materials, pretrained weights and dataset copies are excluded. No open-source license has been selected on the author's behalf; see [RIGHTS.md](../RIGHTS.md).
