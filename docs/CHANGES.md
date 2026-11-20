# Organization and correction record

**English** | [简体中文](CHANGES.zh-CN.md)

The refactor follows the research logic of the original `LLM/scripts/run_sensitivity.py`, `run_sensitivity1.py`, `run_locator.py`, and subset builder. It consolidates shared modules and CLI entry points, excluding duplicated machine paths, server submission instructions, scratch experiments, and hard-coded plotting paths.

| Original issue | Refactored behavior |
| --- | --- |
| Inconsistent embedding IDs | Canonical ID 0; historical -1 recognized |
| Inconsistent baseline/proxy/calibration loss and PPL | Shared valid-token NLL implementation |
| Repeated backward passes per group | One shared backward pass per batch |
| Dropout enabled during proxy scoring | Evaluation mode with gradients and explicit seeds |
| Coarse-to-fine mode omitted fine output | Attention/FFN rescoring and calibration in selected blocks |
| Mixed evaluation universes | Strict default alignment; subset recall against the full matching reference |
| Arbitrary handling of Spearman ties | Average ranks; null for constant vectors |
| Perturbations could remain after exceptions | Restoration guaranteed by context manager |
| Model reloaded for every perturbation | In-place perturbation and restoration |
| Duplicate JS approximation support | JS omitted; PPL/NLL/Top-1 retained |
| Historical records confused with new outputs | Separate historical/reanalysis/runs directories |

These changes can alter experimental conditions and results; the implementation does not claim bitwise reproduction of the thesis. Original thesis text/numbers were not silently replaced. A freezing-training entry point is not included. Validating new implementation effects would require separate real-data evidence; rerunning the full thesis is outside this organization scope.

The existing GitHub repository now uses the organized layout. Original scripts, figures, and data remain in commit history at the [pre-organization version](https://github.com/hema-ai-dev/llm-parameter-sensitivity/tree/7ce1bb4a5894b7ff3a545c80e73525cb7132f92b). Selected numerical exports are under `results/historical` in the current version.
