# Thesis background

**English** | [简体中文](THESIS.zh-CN.md)

**Thesis title (English translation):** Parameter-Perturbation-Based Sensitivity Analysis of Large Language Models.

**Author:** Ma He. The project originates from undergraduate research at Northeast Forestry University. Its main experimental setting is GPT-2 Small and WikiText-2.

The thesis addresses two questions: how explicit perturbations reveal the influence of structural parameter groups on predictions, and how gradient proxies with limited perturbation budgets can locate candidate groups. It discusses model structure, hierarchical perturbations, output differences, and proxy-calibration strategies.

This repository presents organized code and traceable numerical records. The university thesis original remains with the author; it includes administrative information and some third-party figures. The full PDF is not distributed here, and the original thesis has not been edited. Refactoring, metric corrections, and reanalysis are subsequent organization records, not changes to the historical thesis version.

## Resources

- [GPT-2 model](https://huggingface.co/openai-community/gpt2)
- [GPT-2 paper](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- [WikiText dataset](https://huggingface.co/datasets/Salesforce/wikitext)
- [PyTorch](https://pytorch.org/)
- [Transformers](https://github.com/huggingface/transformers)
- [HAWQ-V2](https://arxiv.org/abs/1911.03852)

## Citation guidance

When referencing the project, include the author, project name, [repository URL](https://github.com/hema-ai-dev/llm-parameter-sensitivity), and commit/version used. Cite models, datasets, and papers separately at their original sources.
